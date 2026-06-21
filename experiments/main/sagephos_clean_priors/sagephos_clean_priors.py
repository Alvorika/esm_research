#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

for _thread_var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_thread_var, "4")

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


FEATURE_LABEL = "cross_fitted_kinase_substrate_sitewindow_priors"
KEY_SPECS = (
    ("kinase", "kin_id"),
    ("substrate", "sub_id"),
    ("sitewindow_11mer", "11_mer"),
)
REQUIRED_COLUMNS = {"sample_id", "split", "kin_id", "sub_id", "11_mer", "label"}
SPLITS = ("train", "valid", "test")


@dataclass(frozen=True)
class FeatureBuild:
    matrices: dict[str, np.ndarray]
    feature_names: list[str]
    self_exclusion_pass: bool
    self_exclusion_details: list[str]
    inner_fold_counts: dict[str, int] | None = None


def set_threads(n: int) -> None:
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[name] = str(n)


def load_prepared_rows(path: Path) -> pd.DataFrame:
    rows = pd.read_parquet(path)
    missing = REQUIRED_COLUMNS - set(rows.columns)
    if missing:
        raise ValueError(f"Prepared rows missing required columns: {sorted(missing)}")
    rows = rows.copy()
    rows["label"] = rows["label"].astype(int)
    rows["sample_id"] = rows["sample_id"].astype(str)
    if rows["sample_id"].duplicated().any():
        dupes = rows.loc[rows["sample_id"].duplicated(), "sample_id"].head(5).tolist()
        raise ValueError(f"sample_id must be unique; first duplicates: {dupes}")
    observed_splits = set(rows["split"].astype(str))
    if observed_splits != set(SPLITS):
        raise ValueError(f"Expected splits {SPLITS}, observed {sorted(observed_splits)}")
    return rows


def split_rows(rows: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {split: rows.loc[rows["split"] == split].reset_index(drop=True) for split in SPLITS}


def counts_for(train: pd.DataFrame, key_col: str) -> pd.DataFrame:
    grouped = (
        train.groupby(key_col, dropna=False)["label"]
        .agg(total_count="count", positive_count="sum")
        .reset_index()
    )
    grouped["positive_count"] = grouped["positive_count"].astype(float)
    return grouped


def stat_block_from_counts(total: np.ndarray, pos: np.ndarray) -> np.ndarray:
    total = total.astype(float)
    pos = pos.astype(float)
    smoothed = (pos + 1.0) / (total + 2.0)
    unseen = (total == 0).astype(float)
    return np.column_stack([total, pos, smoothed, unseen]).astype(np.float32)


def full_train_block(train: pd.DataFrame, rows: pd.DataFrame, key_col: str) -> np.ndarray:
    stats = counts_for(train, key_col)
    merged = rows[[key_col]].merge(stats, on=key_col, how="left", sort=False)
    total = merged["total_count"].fillna(0).to_numpy(dtype=float)
    pos = merged["positive_count"].fillna(0).to_numpy(dtype=float)
    return stat_block_from_counts(total, pos)


def loo_train_block(train: pd.DataFrame, key_col: str) -> np.ndarray:
    full = full_train_block(train, train, key_col).astype(float)
    total = np.maximum(full[:, 0] - 1.0, 0.0)
    pos = np.maximum(full[:, 1] - train["label"].to_numpy(dtype=float), 0.0)
    return stat_block_from_counts(total, pos)


def inner_oof_train_block(train: pd.DataFrame, key_col: str, fold_id: np.ndarray) -> np.ndarray:
    out = np.zeros((len(train), 4), dtype=np.float32)
    for fold in sorted(np.unique(fold_id)):
        eval_mask = fold_id == fold
        fold_train = train.loc[~eval_mask]
        out[eval_mask] = full_train_block(fold_train, train.loc[eval_mask], key_col)
    return out


def add_interactions(base: np.ndarray, names: list[str]) -> tuple[np.ndarray, list[str]]:
    idx = {name: i for i, name in enumerate(names)}
    pieces = [base]
    interaction_names: list[str] = []

    def add(name: str, values: np.ndarray) -> None:
        pieces.append(values.reshape(-1, 1).astype(np.float32))
        interaction_names.append(name)

    for left, right in (("kinase", "substrate"), ("kinase", "sitewindow_11mer"), ("substrate", "sitewindow_11mer")):
        add(f"{left}_rate_x_{right}_rate", base[:, idx[f"{left}_smoothed_positive_rate"]] * base[:, idx[f"{right}_smoothed_positive_rate"]])
        add(f"{left}_logtotal_x_{right}_logtotal", np.log1p(base[:, idx[f"{left}_total_count"]]) * np.log1p(base[:, idx[f"{right}_total_count"]]))
        add(f"{left}_unseen_or_{right}_unseen", np.maximum(base[:, idx[f"{left}_unseen"]], base[:, idx[f"{right}_unseen"]]))

    rate_cols = [idx[f"{prefix}_smoothed_positive_rate"] for prefix, _ in KEY_SPECS]
    total_cols = [idx[f"{prefix}_total_count"] for prefix, _ in KEY_SPECS]
    add("mean_smoothed_positive_rate", base[:, rate_cols].mean(axis=1))
    add("max_smoothed_positive_rate", base[:, rate_cols].max(axis=1))
    add("min_smoothed_positive_rate", base[:, rate_cols].min(axis=1))
    add("kinase_substrate_sitewindow_rate_product", np.prod(base[:, rate_cols], axis=1))
    add("sum_log1p_total_counts", np.log1p(base[:, total_cols]).sum(axis=1))
    add("any_unseen", np.maximum.reduce([base[:, idx[f"{prefix}_unseen"]] for prefix, _ in KEY_SPECS]))
    return np.concatenate(pieces, axis=1).astype(np.float32), names + interaction_names


def base_matrix_for(split_parts: dict[str, pd.DataFrame], variant: str, fold_id: np.ndarray | None) -> tuple[dict[str, np.ndarray], list[str]]:
    train = split_parts["train"]
    matrices: dict[str, list[np.ndarray]] = {split: [] for split in SPLITS}
    names: list[str] = []
    for prefix, key_col in KEY_SPECS:
        if variant == "inner_oof":
            if fold_id is None:
                raise ValueError("inner_oof requires fold_id")
            matrices["train"].append(inner_oof_train_block(train, key_col, fold_id))
        elif variant == "loo":
            matrices["train"].append(loo_train_block(train, key_col))
        else:
            raise ValueError(variant)
        for split in ("valid", "test"):
            matrices[split].append(full_train_block(train, split_parts[split], key_col))
        names.extend(
            [
                f"{prefix}_total_count",
                f"{prefix}_positive_count",
                f"{prefix}_smoothed_positive_rate",
                f"{prefix}_unseen",
            ]
        )

    base = {split: np.concatenate(parts, axis=1).astype(np.float32) for split, parts in matrices.items()}
    with_interactions = {}
    final_names: list[str] | None = None
    for split, mat in base.items():
        expanded, expanded_names = add_interactions(mat, names)
        with_interactions[split] = expanded
        if final_names is None:
            final_names = expanded_names
    return with_interactions, final_names or []


def verify_self_exclusion(split_parts: dict[str, pd.DataFrame], matrices: dict[str, np.ndarray], feature_names: list[str], variant: str, fold_id: np.ndarray | None) -> tuple[bool, list[str]]:
    train = split_parts["train"]
    name_to_idx = {name: i for i, name in enumerate(feature_names)}
    details: list[str] = []
    passed = True
    for prefix, key_col in KEY_SPECS:
        total_i = name_to_idx[f"{prefix}_total_count"]
        pos_i = name_to_idx[f"{prefix}_positive_count"]
        observed_total = matrices["train"][:, total_i]
        observed_pos = matrices["train"][:, pos_i]
        if variant == "loo":
            full = full_train_block(train, train, key_col).astype(float)
            expected_total = np.maximum(full[:, 0] - 1.0, 0.0)
            expected_pos = np.maximum(full[:, 1] - train["label"].to_numpy(dtype=float), 0.0)
        elif variant == "inner_oof":
            if fold_id is None:
                raise ValueError("inner_oof requires fold_id")
            expected = inner_oof_train_block(train, key_col, fold_id).astype(float)
            expected_total = expected[:, 0]
            expected_pos = expected[:, 1]
        else:
            raise ValueError(variant)
        total_ok = np.allclose(observed_total, expected_total)
        pos_ok = np.allclose(observed_pos, expected_pos)
        if not (total_ok and pos_ok):
            passed = False
        details.append(f"{prefix}/{key_col}: total_exclusion={'PASS' if total_ok else 'FAIL'}, positive_exclusion={'PASS' if pos_ok else 'FAIL'}")
    return passed, details


def build_features(split_parts: dict[str, pd.DataFrame], variant: str) -> FeatureBuild:
    fold_id: np.ndarray | None = None
    fold_counts: dict[str, int] | None = None
    if variant == "inner_oof":
        y = split_parts["train"]["label"].to_numpy(dtype=int)
        fold_id = np.empty(len(y), dtype=int)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for fold, (_, eval_idx) in enumerate(skf.split(np.zeros(len(y)), y)):
            fold_id[eval_idx] = fold
        fold_counts = {str(int(fold)): int((fold_id == fold).sum()) for fold in sorted(np.unique(fold_id))}
    matrices, feature_names = base_matrix_for(split_parts, variant, fold_id)
    passed, details = verify_self_exclusion(split_parts, matrices, feature_names, variant, fold_id)
    return FeatureBuild(matrices, feature_names, passed, details, fold_counts)


def fit_model(model_name: str, X_train: np.ndarray, y_train: np.ndarray):
    if model_name == "lr":
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=2000,
                solver="lbfgs",
                class_weight="balanced",
                random_state=42,
            ),
        )
    elif model_name == "hgb":
        model = HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=100,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            l2_regularization=0.0,
            early_stopping=False,
            class_weight="balanced",
            random_state=42,
        )
    else:
        raise ValueError(model_name)
    model.fit(X_train, y_train)
    return model


def score_model(model, X_eval: np.ndarray) -> np.ndarray:
    return model.predict_proba(X_eval)[:, 1].astype(np.float32)


def metrics_from_scores(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float | int]:
    pred = (scores >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "auroc": float(roc_auc_score(y_true, scores)),
        "auprc": float(average_precision_score(y_true, scores)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred)),
        "mcc": float(matthews_corrcoef(y_true, pred)),
        "prevalence": float(np.mean(y_true)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def write_predictions(path: Path, rows: pd.DataFrame, scores: np.ndarray, variant: str, model_name: str) -> None:
    pd.DataFrame(
        {
            "sample_id": rows["sample_id"].astype(str),
            "split": rows["split"].astype(str),
            "label": rows["label"].astype(int),
            "score": scores,
            "prediction": (scores >= 0.5).astype(int),
            "feature_label": FEATURE_LABEL,
            "variant": variant,
            "model": model_name,
        }
    ).to_csv(path, index=False)


def write_feature_manifest(path: Path, feature_names: list[str]) -> None:
    rows = []
    for i, name in enumerate(feature_names):
        source = "interaction"
        if name.startswith("kinase_"):
            source = "kinase_train_prior"
        elif name.startswith("substrate_"):
            source = "substrate_train_prior"
        elif name.startswith("sitewindow_11mer_"):
            source = "exact_11mer_sitewindow_train_prior"
        rows.append({"feature_index": i, "feature_name": name, "source": source})
    pd.DataFrame(rows).to_csv(path, index=False)


def write_split_manifest(path: Path, split_parts: dict[str, pd.DataFrame]) -> None:
    rows = []
    for split in SPLITS:
        part = split_parts[split]
        rows.append(
            {
                "split": split,
                "rows": len(part),
                "positives": int(part["label"].sum()),
                "negatives": int((part["label"] == 0).sum()),
                "prevalence": float(part["label"].mean()),
                "first_sample_id": str(part["sample_id"].iloc[0]),
                "last_sample_id": str(part["sample_id"].iloc[-1]),
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)


def write_provenance(
    path: Path,
    prepared_rows: Path,
    variant: str,
    model_name: str,
    feature_build: FeatureBuild,
    split_parts: dict[str, pd.DataFrame],
) -> None:
    lines = [
        "# SAGEPhos Clean Cross-Fitted Priors Provenance",
        "",
        f"- Prepared rows: `{prepared_rows}`",
        f"- Feature label: `{FEATURE_LABEL}`",
        "- Prediction unit: kinase-substrate-site/window.",
        "- Split handling: original `sample_id` and `split` columns from prepared rows were used directly; no row-order inference was used.",
        "- Train-derived priors: valid/test features use complete outer train only.",
        f"- Variant: `{variant}`",
        f"- Model: `{model_name}`",
        "- Excluded feature classes: embeddings, AutoGluon/HPO, exact kinase-substrate pair identity/frequency.",
        "- Explicit exact 11-mer priors: `sitewindow_11mer_total_count`, `sitewindow_11mer_positive_count`, `sitewindow_11mer_smoothed_positive_rate`, `sitewindow_11mer_unseen`.",
        f"- Self-label exclusion verification: {'PASS' if feature_build.self_exclusion_pass else 'FAIL'}",
    ]
    if feature_build.inner_fold_counts is not None:
        lines.append(f"- Inner stratified fold counts, seed 42: `{json.dumps(feature_build.inner_fold_counts, sort_keys=True)}`")
    lines.extend(["", "## Self-Exclusion Checks", ""])
    lines.extend(f"- {detail}" for detail in feature_build.self_exclusion_details)
    lines.extend(["", "## Row Counts", ""])
    for split in SPLITS:
        part = split_parts[split]
        lines.append(f"- {split}: {len(part)} rows, {int(part['label'].sum())} positives, {int((part['label'] == 0).sum())} negatives")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_config(
    path: Path,
    prepared_rows: Path,
    output_root: Path,
    variant: str,
    model_name: str,
    feature_build: FeatureBuild,
) -> None:
    config = {
        "prepared_rows": str(prepared_rows),
        "output_root": str(output_root),
        "feature_label": FEATURE_LABEL,
        "prediction_unit": "kinase-substrate-site/window",
        "variant": variant,
        "inner_oof": {"n_splits": 5, "stratified": True, "seed": 42} if variant == "inner_oof" else None,
        "loo": {"train_rows_exclude_self": True} if variant == "loo" else None,
        "model": model_name,
        "model_params": {
            "lr": {
                "pipeline": ["StandardScaler", "LogisticRegression"],
                "class_weight": "balanced",
                "max_iter": 2000,
                "solver": "lbfgs",
                "random_state": 42,
            },
            "hgb": {
                "estimator": "HistGradientBoostingClassifier",
                "learning_rate": 0.05,
                "max_iter": 100,
                "max_leaf_nodes": 15,
                "min_samples_leaf": 20,
                "l2_regularization": 0.0,
                "early_stopping": False,
                "class_weight": "balanced",
                "random_state": 42,
            },
        }[model_name],
        "keys": [{"feature_prefix": prefix, "column": col} for prefix, col in KEY_SPECS],
        "excluded": ["embeddings", "AutoGluon", "HPO", "exact kinase-substrate pair identity/frequency"],
        "self_exclusion_pass": feature_build.self_exclusion_pass,
        "inner_fold_counts": feature_build.inner_fold_counts,
    }
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    set_threads(args.num_threads)
    prepared_rows = Path(args.prepared_rows)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    rows = load_prepared_rows(prepared_rows)
    parts = split_rows(rows)
    y = {split: parts[split]["label"].to_numpy(dtype=int) for split in SPLITS}

    summary_rows = []
    for variant in ("inner_oof", "loo"):
        feature_build = build_features(parts, variant)
        if not feature_build.self_exclusion_pass:
            raise RuntimeError(f"Self-exclusion verification failed for {variant}")
        for model_name in ("lr", "hgb"):
            run_name = f"{variant}_{model_name}"
            out_dir = output_root / run_name
            out_dir.mkdir(parents=True, exist_ok=True)
            model = fit_model(model_name, feature_build.matrices["train"], y["train"])
            valid_scores = score_model(model, feature_build.matrices["valid"])
            test_scores = score_model(model, feature_build.matrices["test"])

            write_predictions(out_dir / "predictions_valid.csv", parts["valid"], valid_scores, variant, model_name)
            write_predictions(out_dir / "predictions_test.csv", parts["test"], test_scores, variant, model_name)
            metric_rows = []
            for split, scores in (("valid", valid_scores), ("test", test_scores)):
                row = {
                    "feature_label": FEATURE_LABEL,
                    "variant": variant,
                    "model": model_name,
                    "split": split,
                    **metrics_from_scores(y[split], scores),
                }
                metric_rows.append(row)
                summary_rows.append({"run": run_name, **row})
            pd.DataFrame(metric_rows).to_csv(out_dir / "metrics.csv", index=False)
            write_feature_manifest(out_dir / "feature_manifest.csv", feature_build.feature_names)
            write_split_manifest(out_dir / "split_manifest.csv", parts)
            write_config(out_dir / "config.json", prepared_rows, output_root, variant, model_name, feature_build)
            write_provenance(out_dir / "provenance.md", prepared_rows, variant, model_name, feature_build, parts)

    pd.DataFrame(summary_rows).to_csv(output_root / "summary_metrics.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared-rows", default="/workspace/baseline/sagephos/outputs/prepared/prepared_rows.parquet")
    parser.add_argument("--output-root", default="/workspace/outputs/clean_crossfitted_priors/sagephos")
    parser.add_argument("--num-threads", type=int, default=4)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
