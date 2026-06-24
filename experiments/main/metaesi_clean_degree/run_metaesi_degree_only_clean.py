#!/usr/bin/env python3
"""Clean MetaESI degree-only controls.

This rerun uses the existing row split and builds endpoint-frequency features
without feeding each training row's own label back into its features.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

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


ROOT = Path("/workspace/baseline/mvp")
SPLIT_FILE = ROOT / "outputs/esm2_mean_autogluon_2026-06-09/split_assignments.csv"
OUT = ROOT / "outputs/metaesi_degree_only_clean"
PRED_DIR = OUT / "predictions"
CONFIG_FILE = OUT / "config.json"
FULL_BASELINE_AUPRC = 0.7031101021479171
SEED = 42
INNER_FOLDS = 5


FEATURE_COLS = [
    "e3_total_count",
    "e3_positive_count",
    "e3_smoothed_positive_rate",
    "sub_total_count",
    "sub_positive_count",
    "sub_smoothed_positive_rate",
    "e3_unseen",
    "sub_unseen",
    "e3_sub_smoothed_rate_product",
    "e3_sub_smoothed_rate_absdiff",
    "e3_sub_count_product_log1p",
]

INTERACTION_COLS = [
    "e3_sub_smoothed_rate_product",
    "e3_sub_smoothed_rate_absdiff",
    "e3_sub_count_product_log1p",
]


@dataclass
class ResultRow:
    variant: str
    model: str
    split: str
    n_train: int
    n_valid: int
    n_test: int
    train_positive_prevalence: float
    valid_positive_prevalence: float
    test_positive_prevalence: float
    AUROC: float
    AUPRC: float
    Accuracy: float
    Balanced_Accuracy: float
    F1: float
    MCC: float
    chance_adjusted_relative_AUPRC: float
    source_split_file: str
    prediction_file: str
    notes: str


def mkdirs() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)


def load_split() -> pd.DataFrame:
    if not SPLIT_FILE.exists():
        raise FileNotFoundError(SPLIT_FILE)
    df = pd.read_csv(SPLIT_FILE)
    required = ["E3", "SUB", "label", "negative_type", "split"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Split file is missing required columns: {missing}")
    df = df[required].copy()
    df.insert(0, "row_id", np.arange(len(df), dtype=int))
    df["label"] = df["label"].astype(int)
    expected_splits = {"train", "valid", "test"}
    observed_splits = set(df["split"].unique())
    if observed_splits != expected_splits:
        raise ValueError(f"Unexpected split labels: observed={sorted(observed_splits)}, expected={sorted(expected_splits)}")
    if df["row_id"].duplicated().any():
        raise ValueError("Generated row_id is not unique; aborting.")
    return df


def endpoint_counts(source: pd.DataFrame, col: Literal["E3", "SUB"], prefix: Literal["e3", "sub"]) -> pd.DataFrame:
    grouped = (
        source.groupby(col, dropna=False)["label"]
        .agg(total_count="count", positive_count="sum")
        .reset_index()
        .rename(
            columns={
                col: f"{prefix}_id_for_merge",
                "total_count": f"{prefix}_total_count",
                "positive_count": f"{prefix}_positive_count",
            }
        )
    )
    return grouped


def add_derived_features(x: pd.DataFrame) -> pd.DataFrame:
    for prefix in ["e3", "sub"]:
        total = f"{prefix}_total_count"
        pos = f"{prefix}_positive_count"
        rate = f"{prefix}_smoothed_positive_rate"
        unseen = f"{prefix}_unseen"
        x[unseen] = x[total].isna().astype(int)
        x[[total, pos]] = x[[total, pos]].fillna(0.0)
        x[rate] = (x[pos] + 1.0) / (x[total] + 2.0)

    x["e3_sub_smoothed_rate_product"] = x["e3_smoothed_positive_rate"] * x["sub_smoothed_positive_rate"]
    x["e3_sub_smoothed_rate_absdiff"] = (x["e3_smoothed_positive_rate"] - x["sub_smoothed_positive_rate"]).abs()
    x["e3_sub_count_product_log1p"] = np.log1p(x["e3_total_count"]) * np.log1p(x["sub_total_count"])
    return x


def make_eval_features(df: pd.DataFrame, train_source: pd.DataFrame) -> pd.DataFrame:
    """Features for valid/test rows: counts are computed from all outer-train rows."""
    e3 = endpoint_counts(train_source, "E3", "e3")
    sub = endpoint_counts(train_source, "SUB", "sub")
    x = df.copy()
    x = x.merge(e3, left_on="E3", right_on="e3_id_for_merge", how="left").drop(columns=["e3_id_for_merge"])
    x = x.merge(sub, left_on="SUB", right_on="sub_id_for_merge", how="left").drop(columns=["sub_id_for_merge"])
    return add_derived_features(x)


def make_leave_one_edge_out_train_features(train: pd.DataFrame) -> pd.DataFrame:
    """Training features where each row is excluded from its endpoint counts."""
    x = make_eval_features(train, train)
    x["e3_total_count"] = x["e3_total_count"] - 1.0
    x["e3_positive_count"] = x["e3_positive_count"] - x["label"].astype(float)
    x["sub_total_count"] = x["sub_total_count"] - 1.0
    x["sub_positive_count"] = x["sub_positive_count"] - x["label"].astype(float)
    if (x[["e3_total_count", "e3_positive_count", "sub_total_count", "sub_positive_count"]] < 0).any().any():
        raise ValueError("Leave-one-edge-out counts became negative; row mapping is inconsistent.")
    x["e3_unseen"] = (x["e3_total_count"] == 0).astype(int)
    x["sub_unseen"] = (x["sub_total_count"] == 0).astype(int)
    x["e3_smoothed_positive_rate"] = (x["e3_positive_count"] + 1.0) / (x["e3_total_count"] + 2.0)
    x["sub_smoothed_positive_rate"] = (x["sub_positive_count"] + 1.0) / (x["sub_total_count"] + 2.0)
    x["e3_sub_smoothed_rate_product"] = x["e3_smoothed_positive_rate"] * x["sub_smoothed_positive_rate"]
    x["e3_sub_smoothed_rate_absdiff"] = (x["e3_smoothed_positive_rate"] - x["sub_smoothed_positive_rate"]).abs()
    x["e3_sub_count_product_log1p"] = np.log1p(x["e3_total_count"]) * np.log1p(x["sub_total_count"])
    return x


def make_inner_oof_train_features(train: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    """Training features from inner out-of-fold endpoint statistics."""
    train = train.copy()
    train["inner_fold"] = -1
    skf = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=SEED)
    pieces: list[pd.DataFrame] = []
    for fold, (fit_idx, hold_idx) in enumerate(skf.split(train, train["label"])):
        fit_rows = train.iloc[fit_idx].copy()
        hold_rows = train.iloc[hold_idx].copy()
        hold_rows["inner_fold"] = fold
        pieces.append(make_eval_features(hold_rows, fit_rows))
        manifest.loc[manifest["row_id"].isin(hold_rows["row_id"]), "inner_fold"] = fold
    out = pd.concat(pieces, ignore_index=True).sort_values("row_id").reset_index(drop=True)
    if set(out["row_id"]) != set(train["row_id"]):
        raise ValueError("Inner OOF feature assignment did not cover exactly all training rows.")
    return out


def metrics(y_true: np.ndarray, score: np.ndarray) -> dict[str, float | list[list[int]]]:
    pred = (score >= 0.5).astype(int)
    return {
        "AUROC": float(roc_auc_score(y_true, score)),
        "AUPRC": float(average_precision_score(y_true, score)),
        "Accuracy": float(accuracy_score(y_true, pred)),
        "Balanced_Accuracy": float(balanced_accuracy_score(y_true, pred)),
        "F1": float(f1_score(y_true, pred, zero_division=0)),
        "MCC": float(matthews_corrcoef(y_true, pred)),
        "confusion_matrix": confusion_matrix(y_true, pred).tolist(),
    }


def chance_adjusted(auprc: float, prevalence: float) -> float:
    denom = FULL_BASELINE_AUPRC - prevalence
    if denom <= 0:
        return float("nan")
    return float((auprc - prevalence) / denom)


def fit_models(X_train: np.ndarray, y_train: np.ndarray) -> dict[str, object]:
    models: dict[str, object] = {
        "LogisticRegression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
        )
    }
    class_counts = np.bincount(y_train)
    weights = {0: len(y_train) / (2 * class_counts[0]), 1: len(y_train) / (2 * class_counts[1])}
    sample_weight = np.array([weights[int(y)] for y in y_train])
    hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, random_state=SEED)
    hgb.fit_sample_weight = sample_weight  # type: ignore[attr-defined]
    models["HistGradientBoosting_fixed"] = hgb
    return models


def run_variant(
    variant: Literal["leave_one_edge_out", "inner_oof"],
    train_f: pd.DataFrame,
    valid_f: pd.DataFrame,
    test_f: pd.DataFrame,
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
) -> list[ResultRow]:
    X_train = train_f[FEATURE_COLS].to_numpy(dtype=float)
    y_train = train_f["label"].to_numpy(dtype=int)
    X_valid = valid_f[FEATURE_COLS].to_numpy(dtype=float)
    y_valid = valid_f["label"].to_numpy(dtype=int)
    X_test = test_f[FEATURE_COLS].to_numpy(dtype=float)
    y_test = test_f["label"].to_numpy(dtype=int)

    results: list[ResultRow] = []
    for model_name, model in fit_models(X_train, y_train).items():
        if model_name == "HistGradientBoosting_fixed":
            model.fit(X_train, y_train, sample_weight=model.fit_sample_weight)  # type: ignore[attr-defined]
        else:
            model.fit(X_train, y_train)  # type: ignore[attr-defined]

        for split_name, df_split, X, y in [
            ("valid", valid_f, X_valid, y_valid),
            ("test", test_f, X_test, y_test),
        ]:
            score = model.predict_proba(X)[:, 1]  # type: ignore[attr-defined]
            met = metrics(y, score)
            pred = df_split[["row_id", "E3", "SUB", "label", "negative_type", "split"]].copy()
            pred["score"] = score
            pred["pred_label_at_0_5"] = (score >= 0.5).astype(int)
            pred_file = PRED_DIR / f"{variant}_{model_name}_{split_name}_predictions.csv"
            pred.to_csv(pred_file, index=False)

            prevalence = float(y.mean())
            results.append(
                ResultRow(
                    variant=variant,
                    model=model_name,
                    split=split_name,
                    n_train=len(train),
                    n_valid=len(valid),
                    n_test=len(test),
                    train_positive_prevalence=float(train["label"].mean()),
                    valid_positive_prevalence=float(valid["label"].mean()),
                    test_positive_prevalence=float(test["label"].mean()),
                    AUROC=float(met["AUROC"]),
                    AUPRC=float(met["AUPRC"]),
                    Accuracy=float(met["Accuracy"]),
                    Balanced_Accuracy=float(met["Balanced_Accuracy"]),
                    F1=float(met["F1"]),
                    MCC=float(met["MCC"]),
                    chance_adjusted_relative_AUPRC=chance_adjusted(float(met["AUPRC"]), prevalence),
                    source_split_file=str(SPLIT_FILE),
                    prediction_file=str(pred_file),
                    notes=(
                        "Clean degree-only rerun. Training-row endpoint-frequency features exclude self-label information; "
                        "valid/test features use outer training rows only."
                    ),
                )
            )
            (OUT / f"{variant}_{model_name}_{split_name}_metrics.json").write_text(json.dumps(met, indent=2), encoding="utf-8")
    return results


def write_metadata(split: pd.DataFrame, manifest: pd.DataFrame) -> None:
    feature_manifest = pd.DataFrame(
        {
            "feature": FEATURE_COLS,
            "type": ["interaction" if f in INTERACTION_COLS else "endpoint_frequency" for f in FEATURE_COLS],
            "description": [
                "E3 endpoint count from clean training statistics",
                "E3 positive count from clean training statistics",
                "(E3 positive_count + 1) / (E3 total_count + 2)",
                "substrate endpoint count from clean training statistics",
                "substrate positive count from clean training statistics",
                "(substrate positive_count + 1) / (substrate total_count + 2)",
                "1 when E3 total_count is zero in the rows used for that feature",
                "1 when substrate total_count is zero in the rows used for that feature",
                "optional interaction: E3 smoothed rate * substrate smoothed rate",
                "optional interaction: absolute difference between smoothed rates",
                "optional interaction: log1p(E3 count) * log1p(substrate count)",
            ],
        }
    )
    feature_manifest.to_csv(OUT / "feature_manifest.csv", index=False)
    manifest.to_csv(OUT / "split_manifest.csv", index=False)
    config = {
        "experiment": "MetaESI degree-only clean endpoint-frequency rerun",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_split_file": str(SPLIT_FILE),
        "output_dir": str(OUT),
        "outer_split": "existing MetaESI row split from split_assignments.csv",
        "row_mapping": "row_id is assigned from the explicit row order in source split_assignments.csv and saved in split_manifest.csv",
        "variants": {
            "leave_one_edge_out": "training rows exclude the current row from endpoint counts and positive counts",
            "inner_oof": f"outer training rows are split into {INNER_FOLDS} stratified inner folds with seed {SEED}; each inner fold uses endpoint counts from the other inner folds",
            "valid_test": "valid/test rows use endpoint counts from all outer training rows only",
        },
        "smoothing": "(positive_count + 1) / (total_count + 2)",
        "full_input_frozen_baseline_AUPRC_for_chance_adjustment": FULL_BASELINE_AUPRC,
        "models": {
            "primary": "StandardScaler + LogisticRegression(max_iter=2000, class_weight='balanced')",
            "sensitivity": "HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31)",
        },
        "seed": SEED,
        "no_autogluon_hpo": True,
        "no_embedding_regeneration": True,
        "no_label_or_row_changes": True,
    }
    CONFIG_FILE.write_text(json.dumps(config, indent=2), encoding="utf-8")
    (OUT / "provenance.md").write_text(
        "\n".join(
            [
                "# MetaESI Degree-Only Clean Rerun Provenance",
                "",
                f"- Source split: `{SPLIT_FILE}`",
                "- Existing MetaESI row split was reused exactly; no rows, labels, or outer split assignments were changed.",
                "- No embeddings were regenerated and no AutoGluon HPO was run.",
                "- Training-row degree features exclude self-label information.",
                "  - `leave_one_edge_out`: each training row is excluded from its own endpoint counts/rates.",
                f"  - `inner_oof`: outer training rows use {INNER_FOLDS}-fold stratified inner out-of-fold endpoint statistics with seed {SEED}.",
                "- Valid/test endpoint-frequency features are computed from outer training rows only.",
                f"- Chance-adjusted relative AUPRC uses full-input frozen baseline AUPRC = {FULL_BASELINE_AUPRC}.",
                "",
            ]
        ),
        encoding="utf-8",
    )


def main() -> None:
    mkdirs()
    split = load_split()
    train = split[split["split"] == "train"].copy()
    valid = split[split["split"] == "valid"].copy()
    test = split[split["split"] == "test"].copy()
    if train.empty or valid.empty or test.empty:
        raise ValueError("Train/valid/test split is incomplete.")

    manifest = split[["row_id", "E3", "SUB", "label", "negative_type", "split"]].copy()
    manifest["inner_fold"] = -1

    valid_f = make_eval_features(valid, train)
    test_f = make_eval_features(test, train)
    loo_train_f = make_leave_one_edge_out_train_features(train)
    oof_train_f = make_inner_oof_train_features(train, manifest)

    all_results: list[ResultRow] = []
    all_results.extend(run_variant("leave_one_edge_out", loo_train_f, valid_f, test_f, train, valid, test))
    all_results.extend(run_variant("inner_oof", oof_train_f, valid_f, test_f, train, valid, test))
    pd.DataFrame([asdict(r) for r in all_results]).to_csv(OUT / "metrics.csv", index=False)
    write_metadata(split, manifest)

    test_rows = [r for r in all_results if r.split == "test"]
    for r in test_rows:
        print(f"{r.variant}\t{r.model}\tAUROC={r.AUROC:.6f}\tAUPRC={r.AUPRC:.6f}\tadj_rel_AUPRC={r.chance_adjusted_relative_AUPRC:.6f}")


if __name__ == "__main__":
    main()
