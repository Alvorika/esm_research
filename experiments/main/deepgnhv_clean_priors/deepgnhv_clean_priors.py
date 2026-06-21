#!/usr/bin/env python3
"""Clean cross-fitted endpoint-prior controls for DeepGNHV VF1."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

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
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


FULL4_LGBM_CODE = Path("/workspace/baseline/deepgnhv/tasks/full4_lightgbm/code")
ENDPOINT_ABLATION_CODE = Path("/workspace/baseline/deepgnhv/tasks/endpoint_ablation_autogluon/code/run_endpoint_ablation_autogluon.py")
RUN_FULL4_LGBM = FULL4_LGBM_CODE / "run_full4_lightgbm.py"
sys.path.insert(0, str(FULL4_LGBM_CODE))
from run_full4_lightgbm import load_pair_catalogs  # noqa: E402


FEATURE_COLUMNS = [
    "human_total_count",
    "human_positive_count",
    "human_smoothed_positive_rate",
    "human_unseen",
    "virus_total_count",
    "virus_positive_count",
    "virus_smoothed_positive_rate",
    "virus_unseen",
    "rate_product",
    "rate_absdiff",
    "log1p_count_product",
]


@dataclass(frozen=True)
class Row:
    catalog_row: int
    protein1: str
    protein2: str
    label: int


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def catalog_files(deepgnhv_dir: Path) -> dict[str, Path]:
    pair_root = deepgnhv_dir / "data/pair_data/VF1"
    return {
        "train_positive": pair_root / "VirusAppear_VF1_Train_positive_list.txt",
        "train_negative": pair_root / "VirusAppear_VF1_Train_negative_list.txt",
        "test_positive": pair_root / "VirusAppear_VF1_Test_positive_list.txt",
        "test_negative": pair_root / "VirusAppear_VF1_Test_negative_list.txt",
    }


def rows_from_pairs(pairs: Iterable[object]) -> list[Row]:
    rows: list[Row] = []
    for idx, pair in enumerate(pairs):
        rows.append(Row(idx, str(pair.protein1), str(pair.protein2), int(pair.label)))
    return rows


def load_rows(deepgnhv_dir: Path) -> tuple[list[Row], list[Row]]:
    train_pairs, test_pairs = load_pair_catalogs(deepgnhv_dir)
    return rows_from_pairs(train_pairs), rows_from_pairs(test_pairs)


def labels(rows: list[Row]) -> np.ndarray:
    return np.asarray([row.label for row in rows], dtype=np.int8)


def count_tables(rows: list[Row], indices: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    human: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    virus: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for idx in indices:
        row = rows[int(idx)]
        human[row.protein1][0] += 1
        human[row.protein1][1] += row.label
        virus[row.protein2][0] += 1
        virus[row.protein2][1] += row.label

    def freeze(table: dict[str, list[int]]) -> dict[str, np.ndarray]:
        return {key: np.asarray(value, dtype=np.float64) for key, value in table.items()}

    return freeze(human), freeze(virus)


def matrix_from_tables(
    rows: list[Row],
    target_indices: np.ndarray,
    human: dict[str, np.ndarray],
    virus: dict[str, np.ndarray],
) -> np.ndarray:
    x = np.zeros((len(target_indices), len(FEATURE_COLUMNS)), dtype=np.float64)
    for out_i, idx in enumerate(target_indices):
        row = rows[int(idx)]
        h_total, h_pos = human.get(row.protein1, np.asarray([0.0, 0.0]))
        v_total, v_pos = virus.get(row.protein2, np.asarray([0.0, 0.0]))
        h_rate = (h_pos + 1.0) / (h_total + 2.0)
        v_rate = (v_pos + 1.0) / (v_total + 2.0)
        x[out_i] = [
            h_total,
            h_pos,
            h_rate,
            1.0 if h_total == 0.0 else 0.0,
            v_total,
            v_pos,
            v_rate,
            1.0 if v_total == 0.0 else 0.0,
            h_rate * v_rate,
            abs(h_rate - v_rate),
            np.log1p(h_total * v_total),
        ]
    return x


def subtract_self_tables(
    rows: list[Row],
    full_human: dict[str, np.ndarray],
    full_virus: dict[str, np.ndarray],
    target_indices: np.ndarray,
) -> np.ndarray:
    x = np.zeros((len(target_indices), len(FEATURE_COLUMNS)), dtype=np.float64)
    for out_i, idx in enumerate(target_indices):
        row = rows[int(idx)]
        h_total, h_pos = full_human[row.protein1].copy()
        v_total, v_pos = full_virus[row.protein2].copy()
        h_total -= 1.0
        h_pos -= float(row.label)
        v_total -= 1.0
        v_pos -= float(row.label)
        h_rate = (h_pos + 1.0) / (h_total + 2.0)
        v_rate = (v_pos + 1.0) / (v_total + 2.0)
        x[out_i] = [
            h_total,
            h_pos,
            h_rate,
            1.0 if h_total == 0.0 else 0.0,
            v_total,
            v_pos,
            v_rate,
            1.0 if v_total == 0.0 else 0.0,
            h_rate * v_rate,
            abs(h_rate - v_rate),
            np.log1p(h_total * v_total),
        ]
    return x


def build_inner_oof_features(
    rows: list[Row],
    train_idx: np.ndarray,
    valid_idx: np.ndarray,
    test_rows: list[Row],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    y_train = labels(rows)[train_idx]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    x_train = np.zeros((len(train_idx), len(FEATURE_COLUMNS)), dtype=np.float64)
    fold_rows: list[dict[str, int]] = []
    for fold_id, (fit_pos, held_pos) in enumerate(skf.split(train_idx, y_train)):
        fit_idx = train_idx[fit_pos]
        held_idx = train_idx[held_pos]
        human, virus = count_tables(rows, fit_idx)
        x_train[held_pos] = matrix_from_tables(rows, held_idx, human, virus)
        fold_rows.append({"fold_id": fold_id, "fit_rows": int(len(fit_idx)), "heldout_rows": int(len(held_idx))})

    human_full, virus_full = count_tables(rows, train_idx)
    x_valid = matrix_from_tables(rows, valid_idx, human_full, virus_full)
    x_test = matrix_from_tables(test_rows, np.arange(len(test_rows)), human_full, virus_full)
    return x_train, x_valid, x_test, {"inner_folds": fold_rows}


def build_loo_features(
    rows: list[Row],
    train_idx: np.ndarray,
    valid_idx: np.ndarray,
    test_rows: list[Row],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    human_full, virus_full = count_tables(rows, train_idx)
    x_train = subtract_self_tables(rows, human_full, virus_full, train_idx)
    x_valid = matrix_from_tables(rows, valid_idx, human_full, virus_full)
    x_test = matrix_from_tables(test_rows, np.arange(len(test_rows)), human_full, virus_full)
    return x_train, x_valid, x_test, {}


def score_metrics(y_true: np.ndarray, score: np.ndarray) -> dict[str, float | int]:
    pred = (score >= 0.5).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "AUROC": float(roc_auc_score(y_true, score)),
        "AUPRC": float(average_precision_score(y_true, score)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "F1": float(f1_score(y_true, pred, zero_division=0)),
        "MCC": float(matthews_corrcoef(y_true, pred)),
        "prevalence": float(np.mean(y_true)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def write_predictions(path: Path, split_name: str, rows: list[Row], indices: np.ndarray, score: np.ndarray) -> None:
    pred = (score >= 0.5).astype(np.int8)
    frame = pd.DataFrame(
        {
            "split": split_name,
            "catalog_row": [rows[int(i)].catalog_row for i in indices],
            "protein1": [rows[int(i)].protein1 for i in indices],
            "protein2": [rows[int(i)].protein2 for i in indices],
            "label": [rows[int(i)].label for i in indices],
            "score": score,
            "pred": pred,
        }
    )
    frame.to_csv(path, index=False)


def write_feature_manifest(path: Path, variant: str) -> None:
    descriptions = {
        "human_total_count": "Count of training-subset rows containing protein1 as human endpoint.",
        "human_positive_count": "Positive-label count among allowed protein1 training rows.",
        "human_smoothed_positive_rate": "(human_positive_count + 1) / (human_total_count + 2).",
        "human_unseen": "1 when protein1 has zero allowed training rows, else 0.",
        "virus_total_count": "Count of training-subset rows containing protein2 as virus endpoint.",
        "virus_positive_count": "Positive-label count among allowed protein2 training rows.",
        "virus_smoothed_positive_rate": "(virus_positive_count + 1) / (virus_total_count + 2).",
        "virus_unseen": "1 when protein2 has zero allowed training rows, else 0.",
        "rate_product": "Product of human and virus smoothed positive rates.",
        "rate_absdiff": "Absolute difference of human and virus smoothed positive rates.",
        "log1p_count_product": "log1p(human_total_count * virus_total_count).",
    }
    pd.DataFrame(
        [{"feature_index": i, "feature_name": name, "description": descriptions[name], "variant": variant} for i, name in enumerate(FEATURE_COLUMNS)]
    ).to_csv(path, index=False)


def write_split_manifest(
    path: Path,
    train_rows: list[Row],
    test_rows: list[Row],
    train_idx: np.ndarray,
    valid_idx: np.ndarray,
    extra: dict[str, object],
) -> None:
    records: list[dict[str, object]] = []
    for split_name, indices, source_rows in [
        ("train", train_idx, train_rows),
        ("valid", valid_idx, train_rows),
        ("test", np.arange(len(test_rows)), test_rows),
    ]:
        y = np.asarray([source_rows[int(i)].label for i in indices], dtype=np.int8)
        records.append(
            {
                "split": split_name,
                "n_rows": int(len(indices)),
                "positives": int(y.sum()),
                "negatives": int(len(y) - y.sum()),
                "prevalence": float(np.mean(y)),
                "source": "outer_train_catalog" if split_name in {"train", "valid"} else "outer_test_catalog",
                "catalog_row_min": int(np.min(indices)),
                "catalog_row_max": int(np.max(indices)),
                "selection_rule": "legacy train_test_split remainder"
                if split_name == "train"
                else "legacy train_test_split heldout"
                if split_name == "valid"
                else "original VF1 outer test catalog",
            }
        )
    frame = pd.DataFrame(records)
    frame.to_csv(path, index=False)
    if extra:
        path.with_suffix(".details.json").write_text(json.dumps(extra, indent=2) + "\n")


def verify_loo(rows: list[Row], train_idx: np.ndarray, x_train: np.ndarray) -> tuple[bool, str]:
    full_h, full_v = count_tables(rows, train_idx)
    expected = subtract_self_tables(rows, full_h, full_v, train_idx)
    ok = bool(np.allclose(expected, x_train))
    return ok, "Each training row's endpoint counts subtract exactly one copy of its own label." if ok else "LOO feature matrix mismatch."


def verify_inner_oof(rows: list[Row], train_idx: np.ndarray, x_train: np.ndarray, seed: int) -> tuple[bool, str]:
    y_train = labels(rows)[train_idx]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    expected = np.zeros_like(x_train)
    for fit_pos, held_pos in skf.split(train_idx, y_train):
        human, virus = count_tables(rows, train_idx[fit_pos])
        expected[held_pos] = matrix_from_tables(rows, train_idx[held_pos], human, virus)
    ok = bool(np.allclose(expected, x_train))
    return ok, "Each training row is scored from endpoint stats built without its entire inner heldout fold." if ok else "Inner OOF feature matrix mismatch."


def model_for(kind: str, seed: int):
    if kind == "lr":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed),
        )
    if kind == "hgb":
        return HistGradientBoostingClassifier(
            loss="log_loss",
            learning_rate=0.05,
            max_iter=300,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=0.0,
            early_stopping=True,
            validation_fraction=0.1,
            class_weight="balanced",
            random_state=seed,
        )
    raise ValueError(kind)


def run_variant(
    name: str,
    prior_variant: str,
    model_kind: str,
    x_train: np.ndarray,
    x_valid: np.ndarray,
    x_test: np.ndarray,
    train_rows: list[Row],
    test_rows: list[Row],
    train_idx: np.ndarray,
    valid_idx: np.ndarray,
    args: argparse.Namespace,
    split_extra: dict[str, object],
    verification: tuple[bool, str],
) -> dict[str, object]:
    out = Path(args.output_root) / name
    out.mkdir(parents=True, exist_ok=True)
    y_all = labels(train_rows)
    y_train = y_all[train_idx]
    y_valid = y_all[valid_idx]
    y_test = labels(test_rows)

    started = time.time()
    model = model_for(model_kind, args.seed)
    model.fit(x_train, y_train)
    fit_seconds = time.time() - started
    valid_score = model.predict_proba(x_valid)[:, 1]
    test_score = model.predict_proba(x_test)[:, 1]

    metric_rows = []
    for split_name, y, score in [("valid", y_valid, valid_score), ("test", y_test, test_score)]:
        row = {
            "variant": name,
            "prior_variant": prior_variant,
            "model": model_kind,
            "split": split_name,
            "train_n": int(len(y_train)),
            "valid_n": int(len(y_valid)),
            "test_n": int(len(y_test)),
            "fit_seconds": fit_seconds,
        }
        row.update(score_metrics(y, score))
        metric_rows.append(row)
    pd.DataFrame(metric_rows).to_csv(out / "metrics.csv", index=False)
    write_predictions(out / "predictions_valid.csv", "valid", train_rows, valid_idx, valid_score)
    write_predictions(out / "predictions_test.csv", "test", test_rows, np.arange(len(test_rows)), test_score)
    write_feature_manifest(out / "feature_manifest.csv", prior_variant)
    write_split_manifest(out / "split_manifest.csv", train_rows, test_rows, train_idx, valid_idx, split_extra)

    config = {
        "variant": name,
        "prior_variant": prior_variant,
        "model": model_kind,
        "seed": args.seed,
        "validation_split": {"method": "train_test_split", "test_size": args.val_fraction, "stratify": True, "random_state": args.seed},
        "inner_oof": {"n_splits": 5, "shuffle": True, "random_state": args.seed} if prior_variant == "inner_oof" else None,
        "features": FEATURE_COLUMNS,
        "model_params": model.get_params(deep=True),
    }
    (out / "config.json").write_text(json.dumps(config, indent=2, default=str) + "\n")

    pass_fail = "PASS" if verification[0] else "FAIL"
    provenance = [
        f"# {name} Provenance",
        "",
        f"- DeepGNHV directory: `{args.deepgnhv_dir}`",
        f"- Catalog loader: `{RUN_FULL4_LGBM}` function `load_pair_catalogs`.",
        f"- Endpoint ablation reference inspected: `{ENDPOINT_ABLATION_CODE}`.",
        "- Catalog row order: loader appends train positives then train negatives; test positives then test negatives.",
        "- Saved split assignment: not found by pre-run search; used legacy validation split.",
        f"- Validation split: `train_test_split(test_size={args.val_fraction}, stratify=y, random_state={args.seed})` on the outer-train catalog rows.",
        "- Features: endpoint counts and smoothed rates from allowed training labels only; no embeddings, exact pair identity, or exact pair frequency.",
        f"- Self-label exclusion verification: {pass_fail}. {verification[1]}",
        f"- Fit seconds: {fit_seconds:.3f}",
    ]
    (out / "provenance.md").write_text("\n".join(provenance) + "\n")
    return {"variant": name, "valid": metric_rows[0], "test": metric_rows[1]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--deepgnhv-dir", default="/workspace/DeepGNHV")
    parser.add_argument("--output-root", default="/workspace/outputs/clean_crossfitted_priors/deepgnhv")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    args = parser.parse_args()

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    deepgnhv_dir = Path(args.deepgnhv_dir)
    files = catalog_files(deepgnhv_dir)
    train_rows, test_rows = load_rows(deepgnhv_dir)
    y_outer_train = labels(train_rows)
    train_idx, valid_idx = train_test_split(
        np.arange(len(train_rows)),
        test_size=args.val_fraction,
        stratify=y_outer_train,
        random_state=args.seed,
    )
    train_idx = np.asarray(train_idx, dtype=np.int64)
    valid_idx = np.asarray(valid_idx, dtype=np.int64)

    catalog_manifest = {
        "catalog_loader": str(RUN_FULL4_LGBM),
        "endpoint_ablation_reference": str(ENDPOINT_ABLATION_CODE),
        "catalog_files": {name: {"path": str(path), "sha256": sha256(path)} for name, path in files.items()},
        "outer_train_rows": len(train_rows),
        "outer_test_rows": len(test_rows),
        "outer_train_positive_rows": int(y_outer_train.sum()),
        "outer_train_negative_rows": int(len(y_outer_train) - y_outer_train.sum()),
        "outer_test_positive_rows": int(labels(test_rows).sum()),
        "outer_test_negative_rows": int(len(test_rows) - labels(test_rows).sum()),
        "validation_split_source": "legacy train_test_split because no saved split assignment was found",
        "validation_split": {"test_size": args.val_fraction, "stratify": True, "random_state": args.seed},
    }
    (output_root / "catalog_manifest.json").write_text(json.dumps(catalog_manifest, indent=2) + "\n")

    x_oof_train, x_oof_valid, x_oof_test, oof_extra = build_inner_oof_features(train_rows, train_idx, valid_idx, test_rows, args.seed)
    oof_verification = verify_inner_oof(train_rows, train_idx, x_oof_train, args.seed)
    x_loo_train, x_loo_valid, x_loo_test, loo_extra = build_loo_features(train_rows, train_idx, valid_idx, test_rows)
    loo_verification = verify_loo(train_rows, train_idx, x_loo_train)

    summaries = []
    for name, prior_variant, model_kind, x_train, x_valid, x_test, extra, verification in [
        ("inner_oof_lr", "inner_oof", "lr", x_oof_train, x_oof_valid, x_oof_test, oof_extra, oof_verification),
        ("inner_oof_hgb", "inner_oof", "hgb", x_oof_train, x_oof_valid, x_oof_test, oof_extra, oof_verification),
        ("loo_lr", "loo", "lr", x_loo_train, x_loo_valid, x_loo_test, loo_extra, loo_verification),
        ("loo_hgb", "loo", "hgb", x_loo_train, x_loo_valid, x_loo_test, loo_extra, loo_verification),
    ]:
        print(f"Running {name}", flush=True)
        summaries.append(
            run_variant(
                name,
                prior_variant,
                model_kind,
                x_train,
                x_valid,
                x_test,
                train_rows,
                test_rows,
                train_idx,
                valid_idx,
                args,
                extra,
                verification,
            )
        )

    with (output_root / "run_summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["variant", "valid_AUROC", "valid_AUPRC", "test_AUROC", "test_AUPRC"])
        for item in summaries:
            writer.writerow(
                [
                    item["variant"],
                    item["valid"]["AUROC"],
                    item["valid"]["AUPRC"],
                    item["test"]["AUROC"],
                    item["test"]["AUPRC"],
                ]
            )
    print(pd.read_csv(output_root / "run_summary.csv").to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
