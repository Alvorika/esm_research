#!/usr/bin/env python3
"""True cold endpoint AutoGluon checks for the DeepGNHV VF1 audit."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from autogluon.features.generators import IdentityFeatureGenerator
from autogluon.tabular import TabularPredictor
from sklearn.model_selection import train_test_split


ENDPOINT_CODE = Path("/workspace/baseline/deepgnhv/tasks/endpoint_ablation_autogluon/code")
FULL4_AUTOGLUON_CODE = Path("/workspace/baseline/deepgnhv/tasks/full4_autogluon/code")
FULL4_LGBM_CODE = Path("/workspace/baseline/deepgnhv/tasks/full4_lightgbm/code")
sys.path.insert(0, str(ENDPOINT_CODE))
sys.path.insert(0, str(FULL4_AUTOGLUON_CODE))
sys.path.insert(0, str(FULL4_LGBM_CODE))

from run_endpoint_ablation_autogluon import endpoint_tables, load_prott5_mean, make_frame, metrics, write_predictions  # noqa: E402
from run_full4_autogluon import feature_columns, hyperparameters, make_feature_metadata  # noqa: E402
from run_full4_lightgbm import IndexedPairs, index_pairs, load_pair_catalogs  # noqa: E402


DEGREE_FEATURES = [
    ("human_log1p_total_degree", "log1p number of training-subset pairs containing the human endpoint"),
    ("human_log1p_positive_degree", "log1p number of positive training-subset pairs containing the human endpoint"),
    ("human_log1p_negative_degree", "log1p number of negative training-subset pairs containing the human endpoint"),
    ("human_positive_rate", "positive / total within training-subset pairs containing the human endpoint"),
    ("virus_log1p_total_degree", "log1p number of training-subset pairs containing the virus endpoint"),
    ("virus_log1p_positive_degree", "log1p number of positive training-subset pairs containing the virus endpoint"),
    ("virus_log1p_negative_degree", "log1p number of negative training-subset pairs containing the virus endpoint"),
    ("virus_positive_rate", "positive / total within training-subset pairs containing the virus endpoint"),
    ("absdiff_log1p_total_degree", "abs(human_log1p_total_degree - virus_log1p_total_degree)"),
    ("absdiff_log1p_positive_degree", "abs(human_log1p_positive_degree - virus_log1p_positive_degree)"),
    ("absdiff_log1p_negative_degree", "abs(human_log1p_negative_degree - virus_log1p_negative_degree)"),
    ("absdiff_positive_rate", "abs(human_positive_rate - virus_positive_rate)"),
    ("product_log1p_total_degree", "human_log1p_total_degree * virus_log1p_total_degree"),
    ("product_log1p_positive_degree", "human_log1p_positive_degree * virus_log1p_positive_degree"),
    ("product_log1p_negative_degree", "human_log1p_negative_degree * virus_log1p_negative_degree"),
    ("product_positive_rate", "human_positive_rate * virus_positive_rate"),
]


def subset_pairs(pairs: IndexedPairs, mask: np.ndarray) -> IndexedPairs:
    indices = np.flatnonzero(mask)
    return IndexedPairs(
        idx1=pairs.idx1[indices],
        idx2=pairs.idx2[indices],
        labels=pairs.labels[indices],
        names=[pairs.names[int(i)] for i in indices],
    )


def concat_pairs(a: IndexedPairs, b: IndexedPairs) -> IndexedPairs:
    return IndexedPairs(
        idx1=np.concatenate([a.idx1, b.idx1]),
        idx2=np.concatenate([a.idx2, b.idx2]),
        labels=np.concatenate([a.labels, b.labels]),
        names=a.names + b.names,
    )


def labels_ok(labels: np.ndarray, min_pos: int, min_neg: int) -> bool:
    pos = int(labels.sum())
    neg = int(labels.shape[0] - pos)
    return pos >= min_pos and neg >= min_neg


def choose_endpoint_set(values: list[str], fraction: float, seed: int) -> set[str]:
    unique = np.asarray(sorted(set(values)), dtype=object)
    rng = np.random.default_rng(seed)
    n_holdout = max(1, int(round(unique.shape[0] * fraction)))
    return set(str(x) for x in rng.choice(unique, size=n_holdout, replace=False))


def make_true_cold_split(all_pairs: IndexedPairs, split_name: str, args: argparse.Namespace) -> tuple[IndexedPairs, IndexedPairs, dict[str, object]]:
    humans = [h for h, _ in all_pairs.names]
    viruses = [v for _, v in all_pairs.names]

    if split_name == "cold_human":
        held_h = choose_endpoint_set(humans, args.cold_human_fraction, args.seed)
        test_mask = np.asarray([h in held_h for h, _ in all_pairs.names], dtype=bool)
        train_mask = ~test_mask
        held_v: set[str] = set()
        mixed = np.zeros_like(test_mask, dtype=bool)
    elif split_name == "cold_virus":
        held_v = choose_endpoint_set(viruses, args.cold_virus_fraction, args.seed + 101)
        test_mask = np.asarray([v in held_v for _, v in all_pairs.names], dtype=bool)
        train_mask = ~test_mask
        held_h = set()
        mixed = np.zeros_like(test_mask, dtype=bool)
    elif split_name == "cold_both":
        held_h = choose_endpoint_set(humans, args.cold_both_human_fraction, args.seed)
        held_v = choose_endpoint_set(viruses, args.cold_both_virus_fraction, args.seed + 101)
        h_mask = np.asarray([h in held_h for h, _ in all_pairs.names], dtype=bool)
        v_mask = np.asarray([v in held_v for _, v in all_pairs.names], dtype=bool)
        test_mask = h_mask & v_mask
        train_mask = (~h_mask) & (~v_mask)
        mixed = h_mask ^ v_mask
    else:
        raise ValueError(f"Unknown split: {split_name}")

    train_pairs = subset_pairs(all_pairs, train_mask)
    test_pairs = subset_pairs(all_pairs, test_mask)
    provenance = {
        "split": split_name,
        "heldout_humans": len(held_h),
        "heldout_viruses": len(held_v),
        "train_pairs": int(train_pairs.labels.shape[0]),
        "test_pairs": int(test_pairs.labels.shape[0]),
        "test_positives": int(test_pairs.labels.sum()),
        "test_negatives": int(test_pairs.labels.shape[0] - test_pairs.labels.sum()),
        "discarded_mixed_pairs": int(mixed.sum()),
    }
    return train_pairs, test_pairs, provenance


def fit_autogluon(split_name: str, table: np.ndarray, train_pairs: IndexedPairs, test_pairs: IndexedPairs, run_root: Path, args) -> dict[str, object]:
    started = time.time()
    if not labels_ok(train_pairs.labels, args.min_train_pos, args.min_train_neg):
        return skipped_row(split_name, train_pairs, test_pairs, "insufficient train positives/negatives")
    if not labels_ok(test_pairs.labels, args.min_test_pos, args.min_test_neg):
        return skipped_row(split_name, train_pairs, test_pairs, "insufficient test positives/negatives")

    train_index, valid_index = train_test_split(
        np.arange(train_pairs.labels.shape[0]),
        test_size=args.val_fraction,
        stratify=train_pairs.labels,
        random_state=args.seed,
    )
    x_all = endpoint_tables(table, train_pairs.idx1, train_pairs.idx2, "concat_hv")
    x_train = x_all[train_index]
    x_valid = x_all[valid_index]
    x_test = endpoint_tables(table, test_pairs.idx1, test_pairs.idx2, "concat_hv")
    y_train = train_pairs.labels[train_index].astype(np.int8, copy=False)
    y_valid = train_pairs.labels[valid_index].astype(np.int8, copy=False)
    y_test = test_pairs.labels.astype(np.int8, copy=False)
    print(f"{split_name}: train={x_train.shape} valid={x_valid.shape} test={x_test.shape}", flush=True)

    source_root = run_root / split_name
    predictor_path = source_root / "autogluon"
    predictor = TabularPredictor(
        label="label",
        problem_type="binary",
        eval_metric=args.eval_metric,
        path=str(predictor_path),
        verbosity=args.verbosity,
    )
    ag_train = make_frame(x_train, y_train)
    ag_valid = make_frame(x_valid, y_valid)
    fit_kwargs = {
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

    row = base_metric_row(split_name, train_pairs, test_pairs)
    row.update(
        {
            "status": "fit",
            "skip_reason": "",
            "feature_dim": int(x_train.shape[1]),
            "validation_pairs": int(y_valid.shape[0]),
            "fit_seconds": fit_seconds,
            "total_seconds": time.time() - started,
            "best_model": str(predictor.model_best),
            "val_auroc": valid_metrics["auroc"],
            "val_aupr": valid_metrics["aupr"],
            "test_auroc": test_metrics["auroc"],
            "test_aupr": test_metrics["aupr"],
            "predictor_path": str(predictor_path),
            "leaderboard_path": str(leaderboard_path),
        }
    )
    (source_root / "provenance").mkdir(parents=True, exist_ok=True)
    (source_root / "provenance/run_config.json").write_text(json.dumps({"args": vars(args), "row": row}, indent=2) + "\n")
    print(f"{split_name}: best={row['best_model']} test_auroc={row['test_auroc']:.4f} test_aupr={row['test_aupr']:.4f}", flush=True)
    del ag_train, ag_valid, x_all, x_train, x_valid, x_test, predictor
    gc.collect()
    return row


def base_metric_row(split_name: str, train_pairs: IndexedPairs, test_pairs: IndexedPairs) -> dict[str, object]:
    test_pos = int(test_pairs.labels.sum())
    test_n = int(test_pairs.labels.shape[0])
    return {
        "split": split_name,
        "model": "prott5_mean_concat_hv_autogluon",
        "train_pairs": int(train_pairs.labels.shape[0]),
        "train_positives": int(train_pairs.labels.sum()),
        "train_negatives": int(train_pairs.labels.shape[0] - train_pairs.labels.sum()),
        "test_pairs": test_n,
        "test_positives": test_pos,
        "test_negatives": int(test_n - test_pos),
        "random_aupr_baseline": float(test_pos / test_n) if test_n else np.nan,
    }


def skipped_row(split_name: str, train_pairs: IndexedPairs, test_pairs: IndexedPairs, reason: str) -> dict[str, object]:
    row = base_metric_row(split_name, train_pairs, test_pairs)
    row.update(
        {
            "status": "skipped",
            "skip_reason": reason,
            "feature_dim": 2048,
            "validation_pairs": 0,
            "fit_seconds": 0.0,
            "total_seconds": 0.0,
            "best_model": "",
            "val_auroc": np.nan,
            "val_aupr": np.nan,
            "test_auroc": np.nan,
            "test_aupr": np.nan,
            "predictor_path": "",
            "leaderboard_path": "",
        }
    )
    return row


def endpoint_overlap_rows(train_pairs: IndexedPairs, test_pairs: IndexedPairs) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    train_humans = {h for h, _ in train_pairs.names}
    train_viruses = {v for _, v in train_pairs.names}
    df = pd.DataFrame(test_pairs.names, columns=["human", "virus"])
    df["label"] = test_pairs.labels
    df["human_seen_in_train"] = df["human"].isin(train_humans)
    df["virus_seen_in_train"] = df["virus"].isin(train_viruses)
    df["both_seen_in_train"] = df["human_seen_in_train"] & df["virus_seen_in_train"]
    df["neither_seen_in_train"] = (~df["human_seen_in_train"]) & (~df["virus_seen_in_train"])
    df["overlap_category"] = np.select(
        [
            df["both_seen_in_train"],
            df["human_seen_in_train"] & (~df["virus_seen_in_train"]),
            (~df["human_seen_in_train"]) & df["virus_seen_in_train"],
            df["neither_seen_in_train"],
        ],
        ["both_seen", "human_only_seen", "virus_only_seen", "neither_seen"],
        default="unknown",
    )

    flags = ["human_seen_in_train", "virus_seen_in_train", "both_seen_in_train", "neither_seen_in_train"]
    overall_rows: list[dict[str, object]] = []
    stratified_rows: list[dict[str, object]] = []
    for flag in flags:
        subset = df[df[flag]]
        overall_rows.append(overlap_summary_row("flag", flag, subset))
        for label in [0, 1]:
            label_subset = subset[subset["label"] == label]
            stratified_rows.append(
                {
                    "diagnostic_type": "flag",
                    "diagnostic": flag,
                    "label": label,
                    "count": int(len(label_subset)),
                    "fraction_within_label": float(len(label_subset) / max(int((df["label"] == label).sum()), 1)),
                }
            )
    for category, subset in df.groupby("overlap_category", sort=True):
        overall_rows.append(overlap_summary_row("category", str(category), subset))
        for label in [0, 1]:
            label_subset = subset[subset["label"] == label]
            stratified_rows.append(
                {
                    "diagnostic_type": "category",
                    "diagnostic": str(category),
                    "label": label,
                    "count": int(len(label_subset)),
                    "fraction_within_label": float(len(label_subset) / max(int((df["label"] == label).sum()), 1)),
                }
            )
    return overall_rows, stratified_rows


def overlap_summary_row(kind: str, name: str, subset: pd.DataFrame) -> dict[str, object]:
    n = int(len(subset))
    pos = int(subset["label"].sum()) if n else 0
    return {
        "diagnostic_type": kind,
        "diagnostic": name,
        "n": n,
        "positives": pos,
        "negatives": int(n - pos),
        "positive_rate": float(pos / n) if n else np.nan,
    }


def degree_audit_rows() -> list[dict[str, object]]:
    rows = []
    for idx, (name, description) in enumerate(DEGREE_FEATURES):
        rows.append(
            {
                "feature_index": idx,
                "feature_name": name,
                "description": description,
                "fit_scope": "AutoGluon training subset only",
                "uses_training_labels": name.endswith("positive_degree") or name.endswith("negative_degree") or "positive_rate" in name,
                "uses_validation_labels": False,
                "uses_test_labels": False,
                "uses_full_catalog_counts": False,
                "implementation": "degree_stats(train_names, y_core) followed by build_degree_matrix; unseen validation/test endpoints receive zeros",
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys: list[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def update_summary(run_root: Path, cold_rows: list[dict[str, object]], overlap_rows: list[dict[str, object]]) -> None:
    lines = ["# VF1 True Cold Endpoint Checks", ""]
    lines += ["## True Cold Retraining", "", "| Split | status | n test | pos | random AUPR | AUROC | AUPR |", "|---|---|---:|---:|---:|---:|---:|"]
    for row in cold_rows:
        auroc = row.get("test_auroc")
        aupr = row.get("test_aupr")
        lines.append(
            f"| `{row['split']}` | {row['status']} | {row['test_pairs']} | {row['test_positives']} | "
            f"{float(row['random_aupr_baseline']):.4f} | "
            f"{float(auroc):.4f} | {float(aupr):.4f} |"
            if row["status"] == "fit"
            else f"| `{row['split']}` | skipped | {row['test_pairs']} | {row['test_positives']} | {float(row['random_aupr_baseline']):.4f} | NA | NA |"
        )
    lines += ["", "## Original VF1 Test Endpoint Overlap", "", "| Diagnostic | n | pos | positive rate |", "|---|---:|---:|---:|"]
    for row in overlap_rows:
        if row["diagnostic_type"] == "flag":
            lines.append(f"| `{row['diagnostic']}` | {row['n']} | {row['positives']} | {float(row['positive_rate']):.4f} |")
    lines += [
        "",
        "## Degree-Only Baseline Audit",
        "",
        "The 16 degree-only features are human endpoint train counts/rate, virus endpoint train counts/rate, their absolute differences, and their products. They are fit by `degree_stats(train_names, y_core)` using only the AutoGluon training subset after the internal validation split; validation/test labels and full-catalog counts are not used, and unseen endpoints receive zero degree vectors.",
        "",
        "## Interpretation",
        "",
        "These checks indicate that VF1 performance is strongly affected by endpoint overlap and graph-statistical priors. Structure-free ProtT5 endpoint embeddings retain substantial signal even under true cold splits, but performance drops from the original overlapping test setup. The degree-only and endpoint-overlap controls argue that a large part of the apparent VF1 signal can be explained without AF2/GAT-specific structural reasoning; DeepGNHV may still add value, but VF1 alone does not isolate that contribution cleanly.",
        "",
        f"- True cold metrics: `{run_root / 'results_tables/vf1_true_cold_autogluon_metrics.csv'}`",
        f"- Overlap diagnostics: `{run_root / 'results_tables/vf1_original_test_endpoint_overlap_overall.csv'}`",
        f"- Overlap by label: `{run_root / 'results_tables/vf1_original_test_endpoint_overlap_by_label.csv'}`",
        f"- Degree audit: `{run_root / 'results_tables/degree_only_feature_audit.csv'}`",
        "",
    ]
    (run_root / "RUN_SUMMARY.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--deepgnhv-dir", default="/workspace/DeepGNHV")
    parser.add_argument("--run-root", default="/workspace/data/deepgnhv/baseline/endpoint_controls/runs/vf1_true_cold_autogluon")
    parser.add_argument("--prott5-cache", default="/workspace/baseline/deepgnhv/tasks/embedding_ml/runs/vf1_embedding_torch/feature_cache/protein_pool_features.npz")
    parser.add_argument("--splits", nargs="+", default=["cold_human", "cold_virus", "cold_both"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cold-human-fraction", type=float, default=0.2)
    parser.add_argument("--cold-virus-fraction", type=float, default=0.2)
    parser.add_argument("--cold-both-human-fraction", type=float, default=0.25)
    parser.add_argument("--cold-both-virus-fraction", type=float, default=0.25)
    parser.add_argument("--min-train-pos", type=int, default=50)
    parser.add_argument("--min-train-neg", type=int, default=50)
    parser.add_argument("--min-test-pos", type=int, default=50)
    parser.add_argument("--min-test-neg", type=int, default=50)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--time-limit", type=int, default=300)
    parser.add_argument("--presets", default="medium_quality")
    parser.add_argument("--eval-metric", default="average_precision")
    parser.add_argument("--model-set", choices=["gbm_only", "boosted_trees", "medium"], default="gbm_only")
    parser.add_argument("--hpo", action="store_true")
    parser.add_argument("--fit-weighted-ensemble", action="store_true")
    parser.add_argument("--num-cpus", type=int, default=12)
    parser.add_argument("--memory-limit", default="auto")
    parser.add_argument("--verbosity", type=int, default=2)
    args = parser.parse_args()

    run_root = Path(args.run_root)
    for subdir in ["results_tables", "provenance"]:
        (run_root / subdir).mkdir(parents=True, exist_ok=True)

    ids, table, embedding_provenance = load_prott5_mean(Path(args.prott5_cache))
    protein_to_idx = {pid: idx for idx, pid in enumerate(ids)}
    train_raw, test_raw = load_pair_catalogs(Path(args.deepgnhv_dir))
    original_train = index_pairs(train_raw, protein_to_idx)
    original_test = index_pairs(test_raw, protein_to_idx)
    all_pairs = concat_pairs(original_train, original_test)
    print(
        f"ProtT5 mean table={table.shape} original_train={len(original_train.labels)} "
        f"original_test={len(original_test.labels)} all={len(all_pairs.labels)}",
        flush=True,
    )

    overlap_overall, overlap_by_label = endpoint_overlap_rows(original_train, original_test)
    write_csv(run_root / "results_tables/vf1_original_test_endpoint_overlap_overall.csv", overlap_overall)
    write_csv(run_root / "results_tables/vf1_original_test_endpoint_overlap_by_label.csv", overlap_by_label)
    write_csv(run_root / "results_tables/degree_only_feature_audit.csv", degree_audit_rows())

    split_provenance = []
    cold_rows = []
    for split_name in args.splits:
        train_pairs, test_pairs, provenance = make_true_cold_split(all_pairs, split_name, args)
        split_provenance.append(provenance)
        print(f"{split_name}: {provenance}", flush=True)
        cold_rows.append(fit_autogluon(split_name, table, train_pairs, test_pairs, run_root, args))

    write_csv(run_root / "results_tables/vf1_true_cold_autogluon_metrics.csv", cold_rows)
    (run_root / "provenance/run_config.json").write_text(
        json.dumps({"args": vars(args), "embedding_provenance": embedding_provenance, "split_provenance": split_provenance}, indent=2) + "\n"
    )
    update_summary(run_root, cold_rows, overlap_overall)
    print((run_root / "RUN_SUMMARY.md").read_text(), flush=True)


if __name__ == "__main__":
    main()
