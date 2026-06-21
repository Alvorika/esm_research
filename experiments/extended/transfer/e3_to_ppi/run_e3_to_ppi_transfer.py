#!/usr/bin/env python3
"""Apply trained E3-substrate predictors to DeepGNHV PPI catalogs.

This is a deliberately small external-set sanity check. DeepGNHV catalog labels
are treated only as generic PPI labels from that benchmark, not as ground-truth
E3-substrate labels.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


ROOT = Path("/workspace")
DEFAULT_OUT = ROOT / "baseline/trans_test/e3_to_ppi"
DEFAULT_E3_MODEL_RUN = ROOT / "baseline/mvp/outputs/esm2_mean_autogluon_2026-06-09-rerun"
DEFAULT_DEEPGNHV_PAIR_ROOT = ROOT / "DeepGNHV/data/pair_data/VF1"
DEFAULT_DEEPGNHV_ESM_CACHE = (
    ROOT / "baseline/deepgnhv/tasks/sequence_mvp/runs/vf1_esm2_mean_linear/feature_cache/esm2_t33_650M_mean_embeddings.npz"
)
DEFAULT_METAESI_DATASET = ROOT / "MetaESI/data/human/dataset/dataset.csv"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--e3-model-run", type=Path, default=DEFAULT_E3_MODEL_RUN)
    p.add_argument("--deepgnhv-pair-root", type=Path, default=DEFAULT_DEEPGNHV_PAIR_ROOT)
    p.add_argument("--deepgnhv-esm-cache", type=Path, default=DEFAULT_DEEPGNHV_ESM_CACHE)
    p.add_argument("--metaesi-dataset", type=Path, default=DEFAULT_METAESI_DATASET)
    p.add_argument("--datasets", nargs="+", default=["Test", "C1Virus", "C2Virus"])
    p.add_argument("--top-frac", type=float, default=0.01)
    p.add_argument("--max-pairs-per-dataset", type=int, default=0, help="0 means all pairs.")
    return p.parse_args()


def strip_isoform(pid: str) -> str:
    if "-F" in pid:
        return pid.split("-F", 1)[0]
    return pid


def read_catalog(path: Path, label: int) -> pd.DataFrame:
    rows = []
    with path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            p1, p2, *_ = line.rstrip("\n").split("\t")
            rows.append((p1, p2, label))
    return pd.DataFrame(rows, columns=["protein1", "protein2", "ppi_label"])


def load_external_pairs(pair_root: Path, dataset: str, max_pairs: int) -> pd.DataFrame:
    pos = read_catalog(pair_root / f"VirusAppear_VF1_{dataset}_positive_list.txt", 1)
    neg = read_catalog(pair_root / f"VirusAppear_VF1_{dataset}_negative_list.txt", 0)
    pairs = pd.concat([pos, neg], ignore_index=True)
    if max_pairs and len(pairs) > max_pairs:
        pairs = pairs.sample(n=max_pairs, random_state=42).reset_index(drop=True)
    return pairs


def load_embedding_table(path: Path) -> dict[str, np.ndarray]:
    z = np.load(path, allow_pickle=False)
    ids = [str(x) for x in z["protein_ids"]]
    emb = z["embedding"].astype(np.float32, copy=False)
    if emb.ndim != 2 or emb.shape[1] != 1280:
        raise ValueError(f"Expected DeepGNHV ESM cache [N,1280], got {emb.shape}")
    return {pid: emb[i] for i, pid in enumerate(ids)}


def build_full4(pairs: pd.DataFrame, embeddings: dict[str, np.ndarray]) -> tuple[np.ndarray, pd.DataFrame]:
    available = pairs["protein1"].isin(embeddings) & pairs["protein2"].isin(embeddings)
    kept = pairs.loc[available].reset_index(drop=True)
    if kept.empty:
        return np.empty((0, 5120), dtype=np.float32), kept
    p1 = np.stack([embeddings[x] for x in kept["protein1"]]).astype(np.float32)
    p2 = np.stack([embeddings[x] for x in kept["protein2"]]).astype(np.float32)
    x = np.concatenate([p1, p2, np.abs(p1 - p2), p1 * p2], axis=1).astype(np.float32)
    return x, kept


def build_full4_reversed(pairs: pd.DataFrame, embeddings: dict[str, np.ndarray]) -> np.ndarray:
    p1 = np.stack([embeddings[x] for x in pairs["protein2"]]).astype(np.float32)
    p2 = np.stack([embeddings[x] for x in pairs["protein1"]]).astype(np.float32)
    return np.concatenate([p1, p2, np.abs(p1 - p2), p1 * p2], axis=1).astype(np.float32)


def load_e3_sets(metaesi_dataset: Path) -> tuple[set[str], set[str]]:
    df = pd.read_csv(metaesi_dataset, usecols=["E3", "SUB"])
    e3 = set(df["E3"].astype(str))
    # This is a proxy for UPS-associated proteins in this tiny transfer test:
    # any protein appearing as curated E3 or substrate in the MetaESI benchmark.
    ups = set(df["E3"].astype(str)) | set(df["SUB"].astype(str))
    return e3, ups


def thresholds_from_valid(valid_path: Path) -> dict[str, float]:
    valid = pd.read_csv(valid_path)
    y = valid["label"].astype(int).to_numpy()
    score_col = "probability" if "probability" in valid.columns else "prob"
    s = valid[score_col].astype(float).to_numpy()
    candidates = np.unique(np.r_[0.0, s, 1.0])
    best_thr, best_f1 = 0.5, -1.0
    spec_thr, spec_recall = 1.0, -1.0
    for thr in candidates:
        pred = (s >= thr).astype(int)
        f1 = f1_score(y, pred, zero_division=0)
        if f1 > best_f1:
            best_thr, best_f1 = float(thr), float(f1)
        tn = int(((pred == 0) & (y == 0)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        spec = tn / max(tn + fp, 1)
        rec = int(((pred == 1) & (y == 1)).sum()) / max(int((y == 1).sum()), 1)
        if spec >= 0.95 and rec > spec_recall:
            spec_thr, spec_recall = float(thr), float(rec)
    return {"e3_f1_threshold": best_thr, "e3_95spec_threshold": spec_thr}


def score_autogluon(predictor_dir: Path, x: np.ndarray) -> np.ndarray:
    from autogluon.tabular import TabularPredictor

    predictor = TabularPredictor.load(str(predictor_dir))
    frame = pd.DataFrame(x, columns=[f"f{i}" for i in range(x.shape[1])])
    return predictor.predict_proba(frame, as_multiclass=False).to_numpy().astype(float)


def score_model(model_name: str, model_path: Path, x: np.ndarray) -> np.ndarray:
    if model_name == "logistic_regression":
        model = joblib.load(model_path)
        return model.predict_proba(x)[:, 1].astype(float)
    if model_name == "autogluon":
        return score_autogluon(model_path, x)
    raise ValueError(model_name)


def metric_or_nan(func, y: np.ndarray, score: np.ndarray) -> float:
    try:
        return float(func(y, score))
    except Exception:
        return math.nan


def enrichment(scores: np.ndarray, pairs: pd.DataFrame, protein_set: set[str], top_frac: float) -> float:
    flags = np.array(
        [
            strip_isoform(a) in protein_set or strip_isoform(b) in protein_set
            for a, b in zip(pairs["protein1"], pairs["protein2"], strict=True)
        ],
        dtype=bool,
    )
    background = flags.mean()
    if background == 0:
        return math.nan
    k = max(1, int(math.ceil(len(scores) * top_frac)))
    top_idx = np.argsort(scores)[-k:]
    return float(flags[top_idx].mean() / background)


def direction_accuracy(
    forward: np.ndarray,
    reversed_score: np.ndarray,
    pairs: pd.DataFrame,
    e3_set: set[str],
) -> float:
    correct = []
    for f, r, a, b in zip(forward, reversed_score, pairs["protein1"], pairs["protein2"], strict=True):
        a_e3 = strip_isoform(a) in e3_set
        b_e3 = strip_isoform(b) in e3_set
        if a_e3 == b_e3:
            continue
        correct.append(bool(f > r) if a_e3 else bool(r > f))
    if not correct:
        return math.nan
    return float(np.mean(correct))


def write_prediction(path: Path, pairs: pd.DataFrame, score: np.ndarray, reversed_score: np.ndarray | None) -> None:
    out = pairs.copy()
    out["score"] = score
    if reversed_score is not None:
        out["score_reversed"] = reversed_score
        out["direction_delta_forward_minus_reverse"] = score - reversed_score
    out.to_csv(path, index=False)


def empty_metric_row(model_label: str, dataset: str, total_pairs: int) -> dict:
    return {
        "model": model_label,
        "external_dataset": dataset,
        "n_pairs": 0,
        "input_pair_rows": int(total_pairs),
        "ppi_label_available": False,
        "AUROC_on_PPI_label": math.nan,
        "AUPR_on_PPI_label": math.nan,
        "median_score_PPI_pos": math.nan,
        "median_score_PPI_neg": math.nan,
        "positive_call_rate_at_E3_F1_threshold": math.nan,
        "positive_call_rate_at_E3_95spec_threshold": math.nan,
        "top1pct_E3_enrichment": math.nan,
        "top1pct_UPS_enrichment": math.nan,
        "E3_direction_accuracy": math.nan,
        "E3_F1_threshold": math.nan,
        "E3_95spec_threshold": math.nan,
    }


def plot_curves(rows: list[dict], predictions: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]], fig_dir: Path) -> None:
    for dataset in sorted({r["external_dataset"] for r in rows}):
        available_models = sorted(
            {
                r["model"]
                for r in rows
                if r["external_dataset"] == dataset and (r["model"], dataset) in predictions
            }
        )
        if not available_models:
            continue
        plt.figure(figsize=(6, 5))
        for model in available_models:
            y, s = predictions[(model, dataset)]
            fpr, tpr, _ = roc_curve(y, s)
            plt.plot(fpr, tpr, label=f"{model} AUROC={roc_auc_score(y, s):.3f}")
        plt.plot([0, 1], [0, 1], "--", color="0.7", linewidth=1)
        plt.xlabel("False positive rate")
        plt.ylabel("True positive rate")
        plt.title(f"ROC on DeepGNHV {dataset} labels")
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(fig_dir / f"roc_{dataset}.png", dpi=180)
        plt.close()

        plt.figure(figsize=(6, 5))
        for model in available_models:
            y, s = predictions[(model, dataset)]
            precision, recall, _ = precision_recall_curve(y, s)
            plt.plot(recall, precision, label=f"{model} AUPR={average_precision_score(y, s):.3f}")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title(f"PRC on DeepGNHV {dataset} labels")
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(fig_dir / f"prc_{dataset}.png", dpi=180)
        plt.close()


def main() -> None:
    args = parse_args()
    out = args.out_dir
    for d in ["results_tables", "predictions", "figures", "logs"]:
        (out / d).mkdir(parents=True, exist_ok=True)

    config = {
        "e3_model_run": str(args.e3_model_run),
        "deepgnhv_pair_root": str(args.deepgnhv_pair_root),
        "deepgnhv_esm_cache": str(args.deepgnhv_esm_cache),
        "metaesi_dataset": str(args.metaesi_dataset),
        "datasets": args.datasets,
        "top_frac": args.top_frac,
        "notes": [
            "DeepGNHV labels are treated as external generic PPI benchmark labels only.",
            "UPS set is approximated as MetaESI E3 union MetaESI substrate proteins.",
            "Feature layout matches E3-sub full4: [protein1, protein2, absdiff, product].",
        ],
    }
    (out / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    e3_set, ups_set = load_e3_sets(args.metaesi_dataset)
    embeddings = load_embedding_table(args.deepgnhv_esm_cache)
    models = [
        (
            "e3sub_lr_full4",
            "logistic_regression",
            args.e3_model_run / "logistic_regression.joblib",
            thresholds_from_valid(args.e3_model_run / "predictions_logistic_regression_valid.csv"),
        )
    ]
    ag_dir = args.e3_model_run / "autogluon"
    ag_valid = args.e3_model_run / "predictions_autogluon_valid.csv"
    if ag_dir.exists() and ag_valid.exists():
        models.append(("e3sub_autogluon_full4", "autogluon", ag_dir, thresholds_from_valid(ag_valid)))

    rows = []
    curve_predictions = {}
    all_pairs_by_dataset = {}
    zero_coverage = {}
    for dataset in args.datasets:
        pairs = load_external_pairs(args.deepgnhv_pair_root, dataset, args.max_pairs_per_dataset)
        x, kept = build_full4(pairs, embeddings)
        if kept.empty:
            zero_coverage[dataset] = len(pairs)
            print(f"dataset={dataset} has zero pairs with both endpoint embeddings; skipping scoring", flush=True)
            continue
        x_rev = build_full4_reversed(kept, embeddings)
        all_pairs_by_dataset[dataset] = (kept, x, x_rev)

    combined_parts = []
    for dataset, (kept, _, _) in all_pairs_by_dataset.items():
        combined_parts.append(kept.assign(source_external_dataset=dataset))
    if combined_parts:
        combined = pd.concat(combined_parts, ignore_index=True)
        x_combined, combined_kept = build_full4(combined.rename(columns={}), embeddings)
        x_combined_rev = build_full4_reversed(combined_kept, embeddings)
        all_pairs_by_dataset["VF1_external_all"] = (combined_kept, x_combined, x_combined_rev)

    for model_label, model_kind, model_path, thresholds in models:
        for dataset, total_pairs in zero_coverage.items():
            rows.append(empty_metric_row(model_label, dataset, total_pairs))
        for dataset, (kept, x, x_rev) in all_pairs_by_dataset.items():
            print(f"scoring model={model_label} dataset={dataset} n={len(kept)}", flush=True)
            score = score_model(model_kind, model_path, x)
            score_rev = score_model(model_kind, model_path, x_rev)
            y = kept["ppi_label"].astype(int).to_numpy()
            pos = score[y == 1]
            neg = score[y == 0]
            row = {
                "model": model_label,
                "external_dataset": dataset,
                "n_pairs": int(len(kept)),
                "ppi_label_available": bool(np.unique(y).size == 2),
                "AUROC_on_PPI_label": metric_or_nan(roc_auc_score, y, score),
                "AUPR_on_PPI_label": metric_or_nan(average_precision_score, y, score),
                "median_score_PPI_pos": float(np.median(pos)) if len(pos) else math.nan,
                "median_score_PPI_neg": float(np.median(neg)) if len(neg) else math.nan,
                "positive_call_rate_at_E3_F1_threshold": float(np.mean(score >= thresholds["e3_f1_threshold"])),
                "positive_call_rate_at_E3_95spec_threshold": float(np.mean(score >= thresholds["e3_95spec_threshold"])),
                "top1pct_E3_enrichment": enrichment(score, kept, e3_set, args.top_frac),
                "top1pct_UPS_enrichment": enrichment(score, kept, ups_set, args.top_frac),
                "E3_direction_accuracy": direction_accuracy(score, score_rev, kept, e3_set),
                "E3_F1_threshold": thresholds["e3_f1_threshold"],
                "E3_95spec_threshold": thresholds["e3_95spec_threshold"],
            }
            rows.append(row)
            write_prediction(out / "predictions" / f"{model_label}__{dataset}.csv", kept, score, score_rev)
            curve_predictions[(model_label, dataset)] = (y, score)

    results = pd.DataFrame(rows)
    results.to_csv(out / "results_tables" / "e3_to_ppi_transfer_metrics.csv", index=False)
    plot_curves(rows, curve_predictions, out / "figures")

    report = [
        "# E3-substrate predictor transfer to DeepGNHV PPI labels",
        "",
        "This is a small external-set sanity check, not a biological validation of DeepGNHV labels.",
        "",
        "## Definitions",
        "",
        "- External labels: DeepGNHV VF1 catalog positive/negative labels, treated only as generic PPI benchmark labels.",
        "- E3 set: proteins appearing in MetaESI `E3` column.",
        "- UPS proxy set: proteins appearing in MetaESI `E3` or `SUB` columns.",
        "- Direction asymmetry: score(original protein1, protein2) versus score(reversed protein2, protein1); counted only when exactly one endpoint is in the MetaESI E3 set.",
        "",
        "## Outputs",
        "",
        "- `results_tables/e3_to_ppi_transfer_metrics.csv`",
        "- `predictions/*.csv`",
        "- `figures/roc_*.png` and `figures/prc_*.png`",
        "",
        "## Metrics",
        "",
        "```text",
        results.to_string(index=False),
        "```",
        "",
    ]
    (out / "report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"done: {out}", flush=True)


if __name__ == "__main__":
    main()
