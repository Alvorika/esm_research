#!/usr/bin/env python3
"""Endpoint ablation AutoGluon baselines for DeepGNHV VF1.

Feature sets mirror the MetaESI E3/SUB-only audit idea:
    human_only: ProtT5 mean embedding of protein1 only
    virus_only: ProtT5 mean embedding of protein2 only
    concat_hv: [human, virus]
    degree_only: endpoint degree/count features from the AutoGluon training subset only
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from autogluon.common.features.feature_metadata import FeatureMetadata
from autogluon.features.generators import IdentityFeatureGenerator
from autogluon.tabular import TabularPredictor
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


FULL4_AUTOGLUON_CODE = Path("/workspace/baseline/deepgnhv/tasks/full4_autogluon/code")
FULL4_LGBM_CODE = Path("/workspace/baseline/deepgnhv/tasks/full4_lightgbm/code")
sys.path.insert(0, str(FULL4_AUTOGLUON_CODE))
sys.path.insert(0, str(FULL4_LGBM_CODE))
from run_full4_autogluon import feature_columns, hyperparameters, make_feature_metadata  # noqa: E402
from run_full4_lightgbm import index_pairs, load_pair_catalogs  # noqa: E402


def load_prott5_mean(cache_path: Path) -> tuple[list[str], np.ndarray, dict[str, object]]:
    cached = np.load(cache_path, allow_pickle=False)
    ids = [str(x) for x in cached["protein_ids"]]
    table = cached["mean"].astype(np.float32, copy=False)
    missing = [str(x) for x in cached["missing"]] if "missing" in cached.files else []
    return ids, table, {"cache_path": str(cache_path), "pooling": "mean", "embedding_dim": int(table.shape[1]), "missing_count": len(missing)}


def make_frame(x: np.ndarray, y: np.ndarray | None = None) -> pd.DataFrame:
    frame = pd.DataFrame(x, columns=feature_columns(x.shape[1]), copy=False)
    if y is not None:
        frame["label"] = y.astype(np.int8, copy=False)
    return frame


def metrics(y_true: np.ndarray, score: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    pred = (score >= threshold).astype(np.int64)
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "auroc": float(roc_auc_score(y_true, score)),
        "aupr": float(average_precision_score(y_true, score)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
    }


def write_predictions(path: Path, names: list[tuple[str, str]], y_true: np.ndarray, scores: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pred = (scores >= 0.5).astype(np.int64)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["protein1", "protein2", "label", "score", "pred"])
        for (p1, p2), y, score, yhat in zip(names, y_true, scores, pred, strict=True):
            writer.writerow([p1, p2, int(y), float(score), int(yhat)])


def endpoint_tables(table: np.ndarray, idx1: np.ndarray, idx2: np.ndarray, feature_set: str) -> np.ndarray:
    human = table[idx1]
    virus = table[idx2]
    if feature_set == "human_only":
        return human.astype(np.float32, copy=False)
    if feature_set == "virus_only":
        return virus.astype(np.float32, copy=False)
    if feature_set == "concat_hv":
        return np.concatenate([human, virus], axis=1).astype(np.float32, copy=False)
    raise ValueError(f"Unknown endpoint embedding feature set: {feature_set}")


def degree_stats(train_names: list[tuple[str, str]], y_train: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    human_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    virus_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for (human, virus), label in zip(train_names, y_train, strict=True):
        human_counts[human][0] += 1
        virus_counts[virus][0] += 1
        if int(label) == 1:
            human_counts[human][1] += 1
            virus_counts[virus][1] += 1

    def finalize(counts: dict[str, list[int]]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for protein, (total, pos) in counts.items():
            neg = total - pos
            out[protein] = np.asarray(
                [
                    np.log1p(total),
                    np.log1p(pos),
                    np.log1p(neg),
                    pos / max(total, 1),
                ],
                dtype=np.float32,
            )
        return out

    return finalize(human_counts), finalize(virus_counts)


def build_degree_matrix(
    names: list[tuple[str, str]],
    human_stats: dict[str, np.ndarray],
    virus_stats: dict[str, np.ndarray],
) -> np.ndarray:
    zero = np.zeros(4, dtype=np.float32)
    human = np.vstack([human_stats.get(h, zero) for h, _ in names]).astype(np.float32)
    virus = np.vstack([virus_stats.get(v, zero) for _, v in names]).astype(np.float32)
    return np.concatenate([human, virus, np.abs(human - virus), human * virus], axis=1).astype(np.float32)


def build_features(
    feature_set: str,
    table: np.ndarray,
    train_pairs,
    valid_pairs,
    test_pairs,
    train_index: np.ndarray,
    valid_index: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    if feature_set in {"human_only", "virus_only", "concat_hv"}:
        x_train_all = endpoint_tables(table, train_pairs.idx1, train_pairs.idx2, feature_set)
        x_train = x_train_all[train_index]
        x_valid = x_train_all[valid_index]
        x_test = endpoint_tables(table, test_pairs.idx1, test_pairs.idx2, feature_set)
        return x_train, x_valid, x_test, "embedding"

    if feature_set == "degree_only":
        train_names = [train_pairs.names[int(i)] for i in train_index]
        y_core = train_pairs.labels[train_index]
        human_stats, virus_stats = degree_stats(train_names, y_core)
        x_train = build_degree_matrix(train_names, human_stats, virus_stats)
        x_valid = build_degree_matrix(valid_pairs.names, human_stats, virus_stats)
        x_test = build_degree_matrix(test_pairs.names, human_stats, virus_stats)
        return x_train, x_valid, x_test, "degree_from_train_subset"

    raise ValueError(f"Unknown feature set: {feature_set}")


def run_one(feature_set: str, table: np.ndarray, train_pairs, test_pairs, run_root: Path, args: argparse.Namespace) -> dict[str, object]:
    started = time.time()
    y_all = train_pairs.labels.astype(np.int8, copy=False)
    train_index, valid_index = train_test_split(
        np.arange(y_all.shape[0]),
        test_size=args.val_fraction,
        stratify=y_all,
        random_state=args.seed,
    )
    valid_pairs = type(train_pairs)(
        idx1=train_pairs.idx1[valid_index],
        idx2=train_pairs.idx2[valid_index],
        labels=train_pairs.labels[valid_index],
        names=[train_pairs.names[int(i)] for i in valid_index],
    )

    print(f"{feature_set}: building features", flush=True)
    x_train, x_valid, x_test, feature_note = build_features(
        feature_set, table, train_pairs, valid_pairs, test_pairs, train_index, valid_index
    )
    y_train = train_pairs.labels[train_index].astype(np.int8, copy=False)
    y_valid = valid_pairs.labels.astype(np.int8, copy=False)
    y_test = test_pairs.labels.astype(np.int8, copy=False)
    print(f"{feature_set}: train={x_train.shape} valid={x_valid.shape} test={x_test.shape}", flush=True)

    source_root = run_root / feature_set
    predictor_path = source_root / "autogluon"
    ag_train = make_frame(x_train, y_train)
    ag_valid = make_frame(x_valid, y_valid)
    predictor = TabularPredictor(
        label="label",
        problem_type="binary",
        eval_metric=args.eval_metric,
        path=str(predictor_path),
        verbosity=args.verbosity,
    )
    fit_kwargs: dict[str, object] = {
        "train_data": ag_train,
        "tuning_data": ag_valid,
        "time_limit": args.time_limit,
        "presets": args.presets,
        "hyperparameters": hyperparameters(args),
        "feature_generator": IdentityFeatureGenerator(
            features_in=feature_columns(x_train.shape[1]),
            feature_metadata_in=make_feature_metadata(x_train.shape[1]),
            pre_drop_useless=False,
            post_drop_duplicates=False,
            verbosity=args.verbosity,
        ),
        "fit_weighted_ensemble": args.fit_weighted_ensemble,
        "num_cpus": args.num_cpus,
        "num_gpus": 0,
        "memory_limit": args.memory_limit,
    }
    if args.hpo:
        fit_kwargs["hyperparameter_tune_kwargs"] = "auto"
    print(f"{feature_set}: fitting AutoGluon time_limit={args.time_limit}s model_set={args.model_set} hpo={args.hpo}", flush=True)
    fit_started = time.time()
    predictor.fit(**fit_kwargs)
    fit_seconds = time.time() - fit_started

    valid_score = predictor.predict_proba(ag_valid.drop(columns=["label"]), as_multiclass=False).to_numpy()
    test_score = predictor.predict_proba(make_frame(x_test), as_multiclass=False).to_numpy()
    valid_metrics = metrics(y_valid, valid_score)
    test_metrics = metrics(y_test, test_score)
    write_predictions(source_root / "predictions/test_predictions.tsv", test_pairs.names, y_test, test_score)
    leaderboard = predictor.leaderboard(ag_valid, silent=True)
    leaderboard_path = source_root / "results_tables/leaderboard.csv"
    leaderboard_path.parent.mkdir(parents=True, exist_ok=True)
    leaderboard.to_csv(leaderboard_path, index=False)

    row = {
        "experiment": f"prott5_mean:{feature_set}:autogluon",
        "feature_set": feature_set,
        "feature_note": feature_note,
        "model": "autogluon",
        "model_set": args.model_set,
        "hpo": bool(args.hpo),
        "embedding_dim": 1024,
        "feature_dim": int(x_train.shape[1]),
        "train_pairs": int(y_train.shape[0]),
        "validation_pairs": int(y_valid.shape[0]),
        "test_pairs": int(y_test.shape[0]),
        "fit_seconds": fit_seconds,
        "total_seconds": time.time() - started,
        "best_model": str(predictor.model_best),
        "val_auroc": valid_metrics["auroc"],
        "val_aupr": valid_metrics["aupr"],
        "test_auroc": test_metrics["auroc"],
        "test_aupr": test_metrics["aupr"],
        "test_accuracy": test_metrics["accuracy"],
        "test_balanced_accuracy": test_metrics["balanced_accuracy"],
        "test_precision": test_metrics["precision"],
        "test_recall": test_metrics["recall"],
        "test_f1": test_metrics["f1"],
        "predictor_path": str(predictor_path),
        "leaderboard_path": str(leaderboard_path),
    }
    (source_root / "provenance").mkdir(parents=True, exist_ok=True)
    (source_root / "provenance/run_config.json").write_text(json.dumps({"args": vars(args), "row": row}, indent=2) + "\n")
    print(f"{feature_set}: best={row['best_model']} test_auroc={row['test_auroc']:.4f} test_aupr={row['test_aupr']:.4f}", flush=True)
    del ag_train, ag_valid, x_train, x_valid, x_test, predictor
    gc.collect()
    return row


def write_summary(run_root: Path, rows: list[dict[str, object]], metrics_path: Path) -> None:
    best = max(rows, key=lambda row: float(row["test_aupr"]))
    lines = [
        "# VF1 Endpoint Ablation AutoGluon",
        "",
        "ProtT5 mean pooled endpoint ablations using the same VF1 train/test catalogs.",
        "Degree-only features are computed from the AutoGluon train subset only and then applied to validation/test.",
        "",
        "| Feature set | Feature dim | Best model | AUROC | AUPR |",
        "|---|---:|---|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| `{row['feature_set']}` | {row['feature_dim']} | `{row['best_model']}` | "
            f"{float(row['test_auroc']):.4f} | {float(row['test_aupr']):.4f} |"
        )
    lines.extend(
        [
            "",
            "## Best",
            "",
            f"- Experiment: `{best['experiment']}`",
            f"- Test AUROC: `{float(best['test_auroc']):.4f}`",
            f"- Test AUPR: `{float(best['test_aupr']):.4f}`",
            f"- Metrics: `{metrics_path}`",
            "",
        ]
    )
    (run_root / "RUN_SUMMARY.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--deepgnhv-dir", default="/workspace/DeepGNHV")
    parser.add_argument("--run-root", default="/workspace/baseline/deepgnhv/tasks/endpoint_ablation_autogluon/runs/vf1_endpoint_ablation")
    parser.add_argument("--prott5-cache", default="/workspace/baseline/deepgnhv/tasks/embedding_ml/runs/vf1_embedding_torch/feature_cache/protein_pool_features.npz")
    parser.add_argument("--feature-sets", nargs="+", default=["human_only", "virus_only", "concat_hv", "degree_only"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--time-limit", type=int, default=600)
    parser.add_argument("--presets", default="medium_quality")
    parser.add_argument("--eval-metric", default="average_precision")
    parser.add_argument("--model-set", choices=["gbm_only", "boosted_trees", "medium"], default="gbm_only")
    parser.add_argument("--hpo", action="store_true")
    parser.add_argument("--fit-weighted-ensemble", action="store_true")
    parser.add_argument("--num-cpus", type=int, default=max(1, (os.cpu_count() or 1) * 3 // 4))
    parser.add_argument("--memory-limit", default="auto")
    parser.add_argument("--verbosity", type=int, default=2)
    args = parser.parse_args()

    run_root = Path(args.run_root)
    for subdir in ["results_tables", "figures", "provenance"]:
        (run_root / subdir).mkdir(parents=True, exist_ok=True)

    ids, table, provenance = load_prott5_mean(Path(args.prott5_cache))
    protein_to_idx = {pid: idx for idx, pid in enumerate(ids)}
    train_raw, test_raw = load_pair_catalogs(Path(args.deepgnhv_dir))
    train_pairs = index_pairs(train_raw, protein_to_idx)
    test_pairs = index_pairs(test_raw, protein_to_idx)
    print(f"ProtT5 mean table={table.shape} train_pairs={len(train_pairs.labels)} test_pairs={len(test_pairs.labels)}", flush=True)

    rows: list[dict[str, object]] = []
    for feature_set in args.feature_sets:
        rows.append(run_one(feature_set, table, train_pairs, test_pairs, run_root, args))

    metrics_path = run_root / "results_tables/vf1_endpoint_ablation_autogluon_metrics.csv"
    with metrics_path.open("w", newline="") as handle:
        fieldnames = [
            "experiment",
            "feature_set",
            "feature_note",
            "model",
            "model_set",
            "hpo",
            "embedding_dim",
            "feature_dim",
            "train_pairs",
            "validation_pairs",
            "test_pairs",
            "fit_seconds",
            "total_seconds",
            "best_model",
            "val_auroc",
            "val_aupr",
            "test_auroc",
            "test_aupr",
            "test_accuracy",
            "test_balanced_accuracy",
            "test_precision",
            "test_recall",
            "test_f1",
            "predictor_path",
            "leaderboard_path",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    (run_root / "provenance/run_config.json").write_text(
        json.dumps({"args": vars(args), "embedding_provenance": provenance}, indent=2) + "\n"
    )
    write_summary(run_root, rows, metrics_path)
    print((run_root / "RUN_SUMMARY.md").read_text(), flush=True)


if __name__ == "__main__":
    main()
