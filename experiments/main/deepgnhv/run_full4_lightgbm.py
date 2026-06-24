#!/usr/bin/env python3
"""LightGBM baselines on full4 protein-pair features for DeepGNHV VF1.

Full4 feature layout:
    [protein1, protein2, abs(protein1 - protein2), protein1 * protein2]
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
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


@dataclass(frozen=True)
class Pair:
    protein1: str
    protein2: str
    label: int


@dataclass(frozen=True)
class IndexedPairs:
    idx1: np.ndarray
    idx2: np.ndarray
    labels: np.ndarray
    names: list[tuple[str, str]]


def read_pairs(path: Path, label: int) -> list[Pair]:
    rows: list[Pair] = []
    with path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            protein1, protein2, *_ = line.rstrip("\n").split("\t")
            rows.append(Pair(protein1, protein2, label))
    return rows


def index_pairs(pairs: list[Pair], protein_to_idx: dict[str, int]) -> IndexedPairs:
    idx1: list[int] = []
    idx2: list[int] = []
    labels: list[int] = []
    names: list[tuple[str, str]] = []
    for pair in pairs:
        if pair.protein1 not in protein_to_idx or pair.protein2 not in protein_to_idx:
            continue
        idx1.append(protein_to_idx[pair.protein1])
        idx2.append(protein_to_idx[pair.protein2])
        labels.append(pair.label)
        names.append((pair.protein1, pair.protein2))
    return IndexedPairs(
        idx1=np.asarray(idx1, dtype=np.int64),
        idx2=np.asarray(idx2, dtype=np.int64),
        labels=np.asarray(labels, dtype=np.int8),
        names=names,
    )


def load_pair_catalogs(deepgnhv_dir: Path) -> tuple[list[Pair], list[Pair]]:
    pair_root = deepgnhv_dir / "data/pair_data/VF1"
    train = read_pairs(pair_root / "VirusAppear_VF1_Train_positive_list.txt", 1)
    train += read_pairs(pair_root / "VirusAppear_VF1_Train_negative_list.txt", 0)
    test = read_pairs(pair_root / "VirusAppear_VF1_Test_positive_list.txt", 1)
    test += read_pairs(pair_root / "VirusAppear_VF1_Test_negative_list.txt", 0)
    return train, test


def load_esm2_table(cache_path: Path) -> tuple[list[str], np.ndarray, dict[str, object]]:
    cached = np.load(cache_path, allow_pickle=False)
    ids = [str(x) for x in cached["protein_ids"]]
    table = cached["embedding"].astype(np.float32, copy=False)
    missing = [str(x) for x in cached["missing"]] if "missing" in cached.files else []
    return ids, table, {"cache_path": str(cache_path), "embedding_dim": int(table.shape[1]), "missing_count": len(missing)}


def load_prott5_meanmax_table(cache_path: Path) -> tuple[list[str], np.ndarray, dict[str, object]]:
    cached = np.load(cache_path, allow_pickle=False)
    ids = [str(x) for x in cached["protein_ids"]]
    mean = cached["mean"].astype(np.float32, copy=False)
    max_ = cached["max"].astype(np.float32, copy=False)
    table = np.concatenate([mean, max_], axis=1).astype(np.float32, copy=False)
    missing = [str(x) for x in cached["missing"]] if "missing" in cached.files else []
    return ids, table, {"cache_path": str(cache_path), "pooling": "meanmax", "embedding_dim": int(table.shape[1]), "missing_count": len(missing)}


def build_full4_matrix(table: np.ndarray, pairs: IndexedPairs, chunk_size: int = 8192) -> np.ndarray:
    dim = int(table.shape[1])
    features = np.empty((pairs.labels.shape[0], dim * 4), dtype=np.float32)
    for start in range(0, pairs.labels.shape[0], chunk_size):
        end = min(start + chunk_size, pairs.labels.shape[0])
        v1 = table[pairs.idx1[start:end]]
        v2 = table[pairs.idx2[start:end]]
        features[start:end, :dim] = v1
        features[start:end, dim : 2 * dim] = v2
        features[start:end, 2 * dim : 3 * dim] = np.abs(v1 - v2)
        features[start:end, 3 * dim :] = v1 * v2
        if start and start % (chunk_size * 20) == 0:
            print(f"  full4 chunks {start}/{pairs.labels.shape[0]}", flush=True)
    return features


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


def write_predictions(path: Path, pairs: IndexedPairs, scores: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pred = (scores >= 0.5).astype(np.int64)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["protein1", "protein2", "label", "score", "pred"])
        for (p1, p2), label, score, yhat in zip(pairs.names, pairs.labels, scores, pred, strict=True):
            writer.writerow([p1, p2, int(label), float(score), int(yhat)])


def write_importance(path: Path, booster: lgb.Booster) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    split = booster.feature_importance(importance_type="split")
    gain = booster.feature_importance(importance_type="gain")
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["feature_index", "split_importance", "gain_importance"])
        for idx, (split_value, gain_value) in enumerate(zip(split, gain, strict=True)):
            writer.writerow([idx, int(split_value), float(gain_value)])


def run_one(
    source_name: str,
    ids: list[str],
    table: np.ndarray,
    provenance: dict[str, object],
    train_raw: list[Pair],
    test_raw: list[Pair],
    run_root: Path,
    args: argparse.Namespace,
) -> dict[str, object]:
    started = time.time()
    protein_to_idx = {pid: idx for idx, pid in enumerate(ids)}
    train_pairs = index_pairs(train_raw, protein_to_idx)
    test_pairs = index_pairs(test_raw, protein_to_idx)
    print(f"{source_name}: table={table.shape} train_pairs={len(train_pairs.labels)} test_pairs={len(test_pairs.labels)}", flush=True)

    print(f"{source_name}: building train full4", flush=True)
    x_train = build_full4_matrix(table, train_pairs, args.chunk_size)
    print(f"{source_name}: building test full4", flush=True)
    x_test = build_full4_matrix(table, test_pairs, args.chunk_size)
    y_train = train_pairs.labels.astype(np.int8, copy=False)
    y_test = test_pairs.labels.astype(np.int8, copy=False)
    train_index, val_index = train_test_split(
        np.arange(y_train.shape[0]),
        test_size=args.val_fraction,
        stratify=y_train,
        random_state=args.seed,
    )
    pos = float(y_train[train_index].sum())
    neg = float(train_index.shape[0] - pos)
    scale_pos_weight = neg / max(pos, 1.0)

    clf = lgb.LGBMClassifier(
        objective="binary",
        boosting_type="gbdt",
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        num_leaves=args.num_leaves,
        max_depth=args.max_depth,
        min_child_samples=args.min_child_samples,
        subsample=args.subsample,
        subsample_freq=1,
        colsample_bytree=args.colsample_bytree,
        reg_alpha=args.reg_alpha,
        reg_lambda=args.reg_lambda,
        max_bin=args.max_bin,
        bin_construct_sample_cnt=args.bin_construct_sample_cnt,
        histogram_pool_size=args.histogram_pool_size,
        n_jobs=args.n_jobs,
        random_state=args.seed,
        scale_pos_weight=scale_pos_weight,
        force_col_wise=True,
        verbosity=1,
    )
    print(f"{source_name}: fitting LightGBM scale_pos_weight={scale_pos_weight:.3f}", flush=True)
    fit_started = time.time()
    clf.fit(
        x_train[train_index],
        y_train[train_index],
        eval_set=[(x_train[val_index], y_train[val_index])],
        eval_metric=["auc", "average_precision"],
        callbacks=[
            lgb.early_stopping(args.early_stopping_rounds, verbose=True),
            lgb.log_evaluation(args.log_period),
        ],
    )
    fit_seconds = time.time() - fit_started
    val_score = clf.predict_proba(x_train[val_index])[:, 1]
    test_score = clf.predict_proba(x_test)[:, 1]
    val_metrics = metrics(y_train[val_index], val_score)
    test_metrics = metrics(y_test, test_score)

    source_run = run_root / source_name
    model_path = source_run / "models/model.joblib"
    booster_path = source_run / "models/model.txt"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, model_path)
    clf.booster_.save_model(str(booster_path))
    write_predictions(source_run / "predictions/test_predictions.tsv", test_pairs, test_score)
    write_importance(source_run / "results_tables/feature_importance.csv", clf.booster_)

    row = {
        "experiment": f"{source_name}:full4:lightgbm",
        "source": source_name,
        "pair_op": "full4",
        "model": "lightgbm",
        "pooling": provenance.get("pooling", "mean"),
        "embedding_dim": int(table.shape[1]),
        "feature_dim": int(table.shape[1] * 4),
        "train_pairs": int(y_train.shape[0]),
        "validation_pairs": int(val_index.shape[0]),
        "test_pairs": int(y_test.shape[0]),
        "scale_pos_weight": scale_pos_weight,
        "best_iteration": int(clf.best_iteration_ or args.n_estimators),
        "fit_seconds": fit_seconds,
        "total_seconds": time.time() - started,
        "val_auroc": val_metrics["auroc"],
        "val_aupr": val_metrics["aupr"],
        "test_auroc": test_metrics["auroc"],
        "test_aupr": test_metrics["aupr"],
        "test_accuracy": test_metrics["accuracy"],
        "test_balanced_accuracy": test_metrics["balanced_accuracy"],
        "test_precision": test_metrics["precision"],
        "test_recall": test_metrics["recall"],
        "test_f1": test_metrics["f1"],
        "model_path": str(model_path),
        "booster_path": str(booster_path),
        "notes": "full4=[protein1, protein2, abs(protein1-protein2), protein1*protein2]",
    }
    (source_run / "provenance/run_config.json").parent.mkdir(parents=True, exist_ok=True)
    (source_run / "provenance/run_config.json").write_text(
        json.dumps({"args": vars(args), "embedding_provenance": provenance, "row": row}, indent=2) + "\n"
    )
    print(f"{source_name}: test_auroc={row['test_auroc']:.4f} test_aupr={row['test_aupr']:.4f}", flush=True)

    del x_train, x_test, train_index, val_index, clf
    gc.collect()
    return row


def write_summary(run_root: Path, rows: list[dict[str, object]], metrics_path: Path) -> None:
    best = max(rows, key=lambda row: float(row["test_aupr"]))
    lines = [
        "# VF1 Full4 LightGBM Baseline",
        "",
        "Pair features use `[protein1, protein2, abs(protein1-protein2), protein1*protein2]`.",
        "LightGBM is trained with `scale_pos_weight` and train-internal validation early stopping.",
        "",
    ]
    for row in rows:
        lines.extend(
            [
                f"## {row['source']}",
                "",
                f"- Feature dim: `{row['feature_dim']}`",
                f"- Best iteration: `{row['best_iteration']}`",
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
    parser.add_argument("--run-root", default="/workspace/baseline/deepgnhv/tasks/full4_lightgbm/runs/vf1_full4_lgbm")
    parser.add_argument("--esm2-cache", default="/workspace/baseline/deepgnhv/tasks/sequence_mvp/runs/vf1_esm2_mean_linear/feature_cache/esm2_t33_650M_mean_embeddings.npz")
    parser.add_argument("--prott5-cache", default="/workspace/baseline/deepgnhv/tasks/embedding_ml/runs/vf1_embedding_torch/feature_cache/protein_pool_features.npz")
    parser.add_argument("--sources", nargs="+", default=["esm2", "prott5_meanmax"], choices=["esm2", "prott5_meanmax"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--early-stopping-rounds", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=0.07)
    parser.add_argument("--num-leaves", type=int, default=15)
    parser.add_argument("--max-depth", type=int, default=-1)
    parser.add_argument("--min-child-samples", type=int, default=80)
    parser.add_argument("--subsample", type=float, default=0.6)
    parser.add_argument("--colsample-bytree", type=float, default=0.5)
    parser.add_argument("--reg-alpha", type=float, default=0.0)
    parser.add_argument("--reg-lambda", type=float, default=1.0)
    parser.add_argument("--max-bin", type=int, default=63)
    parser.add_argument("--bin-construct-sample-cnt", type=int, default=20000)
    parser.add_argument("--histogram-pool-size", type=int, default=512)
    parser.add_argument("--n-jobs", type=int, default=2)
    parser.add_argument("--chunk-size", type=int, default=4096)
    parser.add_argument("--log-period", type=int, default=25)
    args = parser.parse_args()

    run_root = Path(args.run_root)
    for subdir in ["results_tables", "figures", "provenance"]:
        (run_root / subdir).mkdir(parents=True, exist_ok=True)

    train_raw, test_raw = load_pair_catalogs(Path(args.deepgnhv_dir))
    rows: list[dict[str, object]] = []
    for source in args.sources:
        if source == "esm2":
            ids, table, provenance = load_esm2_table(Path(args.esm2_cache))
            row = run_one("esm2", ids, table, provenance, train_raw, test_raw, run_root, args)
        elif source == "prott5_meanmax":
            ids, table, provenance = load_prott5_meanmax_table(Path(args.prott5_cache))
            row = run_one("prott5_meanmax", ids, table, provenance, train_raw, test_raw, run_root, args)
        else:
            raise ValueError(source)
        rows.append(row)
        del table, ids
        gc.collect()

    metrics_path = run_root / "results_tables/vf1_full4_lightgbm_metrics.csv"
    with metrics_path.open("w", newline="") as handle:
        fieldnames = [
            "experiment",
            "source",
            "pair_op",
            "model",
            "pooling",
            "embedding_dim",
            "feature_dim",
            "train_pairs",
            "validation_pairs",
            "test_pairs",
            "scale_pos_weight",
            "best_iteration",
            "fit_seconds",
            "total_seconds",
            "val_auroc",
            "val_aupr",
            "test_auroc",
            "test_aupr",
            "test_accuracy",
            "test_balanced_accuracy",
            "test_precision",
            "test_recall",
            "test_f1",
            "model_path",
            "booster_path",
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
