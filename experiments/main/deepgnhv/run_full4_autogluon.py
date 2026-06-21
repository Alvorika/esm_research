#!/usr/bin/env python3
"""AutoGluon baselines on full4 protein-pair features for DeepGNHV VF1."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import time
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

import sys

FULL4_LGBM_CODE = Path("/workspace/baseline/deepgnhv/tasks/full4_lightgbm/code")
sys.path.insert(0, str(FULL4_LGBM_CODE))
from run_full4_lightgbm import (  # noqa: E402
    build_full4_matrix,
    index_pairs,
    load_esm2_table,
    load_pair_catalogs,
)


def load_prott5_table(cache_path: Path, pooling: str) -> tuple[list[str], np.ndarray, dict[str, object]]:
    cached = np.load(cache_path, allow_pickle=False)
    ids = [str(x) for x in cached["protein_ids"]]
    if pooling == "mean":
        table = cached["mean"].astype(np.float32, copy=False)
    elif pooling == "max":
        table = cached["max"].astype(np.float32, copy=False)
    elif pooling == "meanmax":
        mean = cached["mean"].astype(np.float32, copy=False)
        max_ = cached["max"].astype(np.float32, copy=False)
        table = np.concatenate([mean, max_], axis=1).astype(np.float32, copy=False)
    else:
        raise ValueError(f"Unknown ProtT5 pooling: {pooling}")
    missing = [str(x) for x in cached["missing"]] if "missing" in cached.files else []
    return ids, table, {"cache_path": str(cache_path), "pooling": pooling, "embedding_dim": int(table.shape[1]), "missing_count": len(missing)}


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


def feature_columns(dim: int) -> list[str]:
    return [f"f{i}" for i in range(dim)]


def make_frame(x: np.ndarray, y: np.ndarray | None = None) -> pd.DataFrame:
    frame = pd.DataFrame(x, columns=feature_columns(x.shape[1]), copy=False)
    if y is not None:
        frame["label"] = y.astype(np.int8, copy=False)
    return frame


def make_feature_metadata(dim: int) -> FeatureMetadata:
    return FeatureMetadata(type_map_raw={name: "float" for name in feature_columns(dim)})


def write_predictions(path: Path, names: list[tuple[str, str]], y_true: np.ndarray, scores: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pred = (scores >= 0.5).astype(np.int64)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["protein1", "protein2", "label", "score", "pred"])
        for (p1, p2), y, score, yhat in zip(names, y_true, scores, pred, strict=True):
            writer.writerow([p1, p2, int(y), float(score), int(yhat)])


def hyperparameters(args: argparse.Namespace) -> dict[str, object]:
    if args.model_set == "gbm_only":
        return {
            "GBM": [
                {"extra_trees": False, "ag_args": {"name_suffix": "Base"}},
                {"extra_trees": True, "ag_args": {"name_suffix": "XT"}},
            ],
        }
    if args.model_set == "boosted_trees":
        return {
            "GBM": [
                {"extra_trees": False, "ag_args": {"name_suffix": "Base"}},
                {"extra_trees": True, "ag_args": {"name_suffix": "XT"}},
            ],
            "XGB": {},
            "CAT": {},
        }
    if args.model_set == "medium":
        return "default"
    raise ValueError(f"Unknown model set: {args.model_set}")


def run_one(
    source: str,
    ids: list[str],
    table: np.ndarray,
    provenance: dict[str, object],
    train_raw,
    test_raw,
    run_root: Path,
    args: argparse.Namespace,
) -> dict[str, object]:
    started = time.time()
    source_root = run_root / source
    source_root.mkdir(parents=True, exist_ok=True)
    protein_to_idx = {pid: idx for idx, pid in enumerate(ids)}
    train_pairs = index_pairs(train_raw, protein_to_idx)
    test_pairs = index_pairs(test_raw, protein_to_idx)
    print(f"{source}: table={table.shape} train_pairs={len(train_pairs.labels)} test_pairs={len(test_pairs.labels)}", flush=True)

    print(f"{source}: building full4 train/test matrices", flush=True)
    x_train = build_full4_matrix(table, train_pairs, args.chunk_size)
    x_test = build_full4_matrix(table, test_pairs, args.chunk_size)
    y_train = train_pairs.labels.astype(np.int8, copy=False)
    y_test = test_pairs.labels.astype(np.int8, copy=False)

    train_index, val_index = train_test_split(
        np.arange(y_train.shape[0]),
        test_size=args.val_fraction,
        stratify=y_train,
        random_state=args.seed,
    )
    ag_train = make_frame(x_train[train_index], y_train[train_index])
    ag_valid = make_frame(x_train[val_index], y_train[val_index])
    del x_train
    gc.collect()

    predictor_path = source_root / "autogluon"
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
            features_in=feature_columns(x_test.shape[1]),
            feature_metadata_in=make_feature_metadata(x_test.shape[1]),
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
    print(f"{source}: fitting AutoGluon time_limit={args.time_limit}s model_set={args.model_set} hpo={args.hpo}", flush=True)
    fit_started = time.time()
    predictor.fit(**fit_kwargs)
    fit_seconds = time.time() - fit_started

    val_score = predictor.predict_proba(ag_valid.drop(columns=["label"]), as_multiclass=False).to_numpy()
    test_score = predictor.predict_proba(make_frame(x_test), as_multiclass=False).to_numpy()
    val_metrics = metrics(y_train[val_index], val_score)
    test_metrics = metrics(y_test, test_score)
    write_predictions(source_root / "predictions/test_predictions.tsv", test_pairs.names, y_test, test_score)

    leaderboard = predictor.leaderboard(ag_valid, silent=True)
    leaderboard_path = source_root / "results_tables/leaderboard.csv"
    leaderboard_path.parent.mkdir(parents=True, exist_ok=True)
    leaderboard.to_csv(leaderboard_path, index=False)

    row = {
        "experiment": f"{source}:full4:autogluon",
        "source": source,
        "pair_op": "full4",
        "model": "autogluon",
        "model_set": args.model_set,
        "hpo": bool(args.hpo),
        "pooling": provenance.get("pooling", "mean"),
        "embedding_dim": int(table.shape[1]),
        "feature_dim": int(table.shape[1] * 4),
        "train_pairs": int(y_train.shape[0]),
        "validation_pairs": int(val_index.shape[0]),
        "test_pairs": int(y_test.shape[0]),
        "fit_seconds": fit_seconds,
        "total_seconds": time.time() - started,
        "best_model": str(predictor.model_best),
        "val_auroc": val_metrics["auroc"],
        "val_aupr": val_metrics["aupr"],
        "test_auroc": test_metrics["auroc"],
        "test_aupr": test_metrics["aupr"],
        "test_accuracy": test_metrics["accuracy"],
        "test_balanced_accuracy": test_metrics["balanced_accuracy"],
        "test_precision": test_metrics["precision"],
        "test_recall": test_metrics["recall"],
        "test_f1": test_metrics["f1"],
        "predictor_path": str(predictor_path),
        "leaderboard_path": str(leaderboard_path),
        "notes": "full4=[protein1, protein2, abs(protein1-protein2), protein1*protein2]",
    }
    (source_root / "provenance").mkdir(parents=True, exist_ok=True)
    (source_root / "provenance/run_config.json").write_text(
        json.dumps({"args": vars(args), "embedding_provenance": provenance, "row": row}, indent=2) + "\n"
    )
    print(f"{source}: best={row['best_model']} test_auroc={row['test_auroc']:.4f} test_aupr={row['test_aupr']:.4f}", flush=True)

    del ag_train, ag_valid, x_test, predictor
    gc.collect()
    return row


def write_summary(run_root: Path, rows: list[dict[str, object]], metrics_path: Path) -> None:
    best = max(rows, key=lambda row: float(row["test_aupr"]))
    lines = [
        "# VF1 Full4 AutoGluon Baseline",
        "",
        "Pair features use `[protein1, protein2, abs(protein1-protein2), protein1*protein2]`.",
        "AutoGluon uses train-internal validation and `average_precision` by default.",
        "",
    ]
    for row in rows:
        lines.extend(
            [
                f"## {row['source']}",
                "",
                f"- Model set: `{row['model_set']}`",
                f"- HPO: `{row['hpo']}`",
                f"- Best model: `{row['best_model']}`",
                f"- Feature dim: `{row['feature_dim']}`",
                f"- Test AUROC: `{float(row['test_auroc']):.4f}`",
                f"- Test AUPR: `{float(row['test_aupr']):.4f}`",
                "",
            ]
        )
    lines.extend(
        [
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
    parser.add_argument("--run-root", default="/workspace/baseline/deepgnhv/tasks/full4_autogluon/runs/vf1_full4_autogluon")
    parser.add_argument("--esm2-cache", default="/workspace/baseline/deepgnhv/tasks/sequence_mvp/runs/vf1_esm2_mean_linear/feature_cache/esm2_t33_650M_mean_embeddings.npz")
    parser.add_argument("--prott5-cache", default="/workspace/baseline/deepgnhv/tasks/embedding_ml/runs/vf1_embedding_torch/feature_cache/protein_pool_features.npz")
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["esm2", "prott5_meanmax"],
        choices=["esm2", "prott5_mean", "prott5_max", "prott5_meanmax"],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--time-limit", type=int, default=900)
    parser.add_argument("--presets", default="medium_quality")
    parser.add_argument("--eval-metric", default="average_precision")
    parser.add_argument("--model-set", choices=["gbm_only", "boosted_trees", "medium"], default="boosted_trees")
    parser.add_argument("--hpo", action="store_true")
    parser.add_argument("--fit-weighted-ensemble", action="store_true")
    parser.add_argument("--num-cpus", type=int, default=max(1, (os.cpu_count() or 1) * 3 // 4))
    parser.add_argument("--memory-limit", default="auto")
    parser.add_argument("--chunk-size", type=int, default=4096)
    parser.add_argument("--verbosity", type=int, default=2)
    args = parser.parse_args()

    run_root = Path(args.run_root)
    for subdir in ["results_tables", "figures", "provenance"]:
        (run_root / subdir).mkdir(parents=True, exist_ok=True)

    train_raw, test_raw = load_pair_catalogs(Path(args.deepgnhv_dir))
    rows: list[dict[str, object]] = []
    for source in args.sources:
        if source == "esm2":
            ids, table, provenance = load_esm2_table(Path(args.esm2_cache))
        elif source.startswith("prott5_"):
            ids, table, provenance = load_prott5_table(Path(args.prott5_cache), source.removeprefix("prott5_"))
        else:
            raise ValueError(source)
        rows.append(run_one(source, ids, table, provenance, train_raw, test_raw, run_root, args))
        del ids, table
        gc.collect()

    metrics_path = run_root / "results_tables/vf1_full4_autogluon_metrics.csv"
    with metrics_path.open("w", newline="") as handle:
        fieldnames = [
            "experiment",
            "source",
            "pair_op",
            "model",
            "model_set",
            "hpo",
            "pooling",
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
            "notes",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    (run_root / "provenance/run_config.json").write_text(json.dumps(vars(args), indent=2) + "\n")
    write_summary(run_root, rows, metrics_path)
    print((run_root / "RUN_SUMMARY.md").read_text(), flush=True)


if __name__ == "__main__":
    main()
