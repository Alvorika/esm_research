#!/usr/bin/env python3
"""GARD-selected frozen ESM2 pooling baseline for the MetaESI audit.

This deliberately avoids MetaESI's GAT, contact-map message passing, local
Transformer, decoder, and meta-learning code. It only asks whether GARD-selected
residue regions plus a standard tabular classifier explain much of the signal.
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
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
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
SEED = 42
DEFAULT_PAIRS = ROOT / "outputs/prepared_dataset_audit/expanded_pairs_1pos_2neg.csv"
DEFAULT_WHOLE = ROOT / "outputs/esm2_mean_autogluon_2026-06-09/pooled_protein_embeddings.npz"
DEFAULT_E3_H5 = Path("/workspace/MetaESI/data/human/features/MetaESI_features_e3.hdf5")
DEFAULT_SUB_H5 = Path("/workspace/MetaESI/data/human/features/MetaESI_features_sub.hdf5")
DEFAULT_OUT = ROOT / "outputs/gard_selected_pooling_baseline"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pairs_csv", type=Path, default=DEFAULT_PAIRS)
    p.add_argument("--whole_pooled_npz", type=Path, default=DEFAULT_WHOLE)
    p.add_argument("--e3_hdf5", type=Path, default=DEFAULT_E3_H5)
    p.add_argument("--sub_hdf5", type=Path, default=DEFAULT_SUB_H5)
    p.add_argument("--out_dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--pooling", choices=["mean", "max", "mean_max"], default="mean")
    p.add_argument("--n_splits", type=int, default=5)
    p.add_argument("--splits", nargs="+", default=["row", "E3-cold", "SUB-cold"])
    return p.parse_args()


def load_whole_pooled(path: Path) -> dict[str, np.ndarray]:
    z = np.load(path, allow_pickle=True)
    return {str(pid): emb.astype(np.float32) for pid, emb in zip(z["protein_ids"], z["embeddings"])}


def pool_matrix(x: np.ndarray, pooling: str) -> np.ndarray:
    if x.ndim != 2 or x.shape[1] != 1280 or x.shape[0] == 0:
        raise ValueError(f"expected non-empty [L, 1280] matrix, got {x.shape}")
    if pooling == "mean":
        return x.mean(axis=0).astype(np.float32)
    if pooling == "max":
        return x.max(axis=0).astype(np.float32)
    return np.concatenate([x.mean(axis=0), x.max(axis=0)]).astype(np.float32)


def load_gard_pooled(
    protein_ids: list[str],
    e3_h5: Path,
    sub_h5: Path,
    whole: dict[str, np.ndarray],
    pooling: str,
):
    e3_out, sub_out = {}, {}
    counts, fallback = [], []

    with h5py.File(e3_h5, "r") as e3f, h5py.File(sub_h5, "r") as subf:
        for pid in protein_ids:
            if pid not in whole:
                raise ValueError(f"Missing whole-protein fallback embedding for {pid}")
            fallback_vec = whole[pid]
            if pooling == "mean_max":
                fallback_vec = np.concatenate([fallback_vec, fallback_vec]).astype(np.float32)

            try:
                e = np.asarray(e3f[pid]["E"], dtype=np.float32)
                e3_out[pid] = pool_matrix(e, pooling)
                e3_count = int(e.shape[0])
                e3_source = "gard"
            except Exception as exc:
                e3_out[pid] = fallback_vec.astype(np.float32)
                e3_count = 0
                e3_source = "whole_fallback"
                fallback.append({"protein_id": pid, "role": "E3", "reason": f"{type(exc).__name__}: {exc}"})

            try:
                group = subf[pid]
                frag_keys = sorted([k for k in group.keys() if k.isdigit()], key=lambda x: int(x))
                mats = [np.asarray(group[k], dtype=np.float32) for k in frag_keys if np.asarray(group[k]).size > 0]
                if not mats:
                    raise ValueError("no numeric substrate fragment datasets")
                s = np.concatenate(mats, axis=0)
                sub_out[pid] = pool_matrix(s, pooling)
                sub_count = int(s.shape[0])
                sub_fragments = int(len(mats))
                sub_source = "gard"
            except Exception as exc:
                sub_out[pid] = fallback_vec.astype(np.float32)
                sub_count = 0
                sub_fragments = 0
                sub_source = "whole_fallback"
                fallback.append({"protein_id": pid, "role": "SUB", "reason": f"{type(exc).__name__}: {exc}"})

            counts.append(
                {
                    "protein_id": pid,
                    "e3_selected_residue_count": e3_count,
                    "sub_selected_residue_count": sub_count,
                    "sub_fragment_count": sub_fragments,
                    "e3_source": e3_source,
                    "sub_source": sub_source,
                }
            )

    return e3_out, sub_out, pd.DataFrame(counts), pd.DataFrame(fallback)


def build_pair_features(pairs: pd.DataFrame, e3_pool: dict[str, np.ndarray], sub_pool: dict[str, np.ndarray]) -> np.ndarray:
    e3 = np.stack([e3_pool[x] for x in pairs["E3"].astype(str)]).astype(np.float32)
    sub = np.stack([sub_pool[x] for x in pairs["SUB"].astype(str)]).astype(np.float32)
    return np.concatenate([e3, sub, np.abs(e3 - sub), e3 * sub], axis=1).astype(np.float32)


def make_splits(pairs: pd.DataFrame, y: np.ndarray, requested: list[str], n_splits: int):
    splits = {}
    if "row" in requested:
        splits["row"] = list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))
    if "E3-cold" in requested:
        splits["E3-cold"] = list(
            StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED).split(
                np.zeros(len(y)), y, groups=pairs["E3"].astype(str).to_numpy()
            )
        )
    if "SUB-cold" in requested:
        splits["SUB-cold"] = list(
            StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED).split(
                np.zeros(len(y)), y, groups=pairs["SUB"].astype(str).to_numpy()
            )
        )
    return splits


def overlap_stats(pairs: pd.DataFrame, train_idx: np.ndarray, val_idx: np.ndarray, split: str, fold: int) -> dict:
    train = pairs.iloc[train_idx]
    val = pairs.iloc[val_idx]
    train_e3, val_e3 = set(train["E3"].astype(str)), set(val["E3"].astype(str))
    train_sub, val_sub = set(train["SUB"].astype(str)), set(val["SUB"].astype(str))
    train_pair = set(zip(train["E3"].astype(str), train["SUB"].astype(str)))
    val_pair = set(zip(val["E3"].astype(str), val["SUB"].astype(str)))
    return {
        "split": split,
        "fold": fold,
        "train_rows": int(len(train)),
        "val_rows": int(len(val)),
        "train_pos": int(train["label"].sum()),
        "val_pos": int(val["label"].sum()),
        "e3_val_overlap_fraction": float(len(train_e3 & val_e3) / max(len(val_e3), 1)),
        "sub_val_overlap_fraction": float(len(train_sub & val_sub) / max(len(val_sub), 1)),
        "pair_val_overlap_fraction": float(len(train_pair & val_pair) / max(len(val_pair), 1)),
    }


def metric_row(y_true, y_prob, **meta) -> dict:
    y_pred = (y_prob >= 0.5).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        **meta,
        "n": int(len(y_true)),
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "auprc": float(average_precision_score(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
    }


def fit_lr(X_train, y_train, X_val):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, solver="lbfgs", class_weight="balanced", n_jobs=16, random_state=SEED),
    )
    model.fit(X_train, y_train)
    return model.predict_proba(X_val)[:, 1]


def fit_lgbm(X_train, y_train, X_val):
    model = LGBMClassifier(
        objective="binary",
        n_estimators=220,
        learning_rate=0.04,
        num_leaves=64,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        random_state=SEED,
        n_jobs=8,
        deterministic=True,
        force_col_wise=True,
        verbose=-1,
    )
    model.fit(X_train, y_train)
    return model.predict_proba(X_val)[:, 1]


def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    return (
        metrics.groupby(["split", "model"], as_index=False)
        .agg(
            folds=("fold", "count"),
            auroc_mean=("auroc", "mean"),
            auroc_std=("auroc", "std"),
            auprc_mean=("auprc", "mean"),
            auprc_std=("auprc", "std"),
            accuracy_mean=("accuracy", "mean"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            f1_mean=("f1", "mean"),
            mcc_mean=("mcc", "mean"),
        )
        .sort_values(["split", "auprc_mean"], ascending=[True, False])
    )


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pairs = pd.read_csv(args.pairs_csv)
    pairs["E3"] = pairs["E3"].astype(str)
    pairs["SUB"] = pairs["SUB"].astype(str)
    y = pairs["label"].astype(int).to_numpy()
    proteins = sorted(set(pairs["E3"]) | set(pairs["SUB"]))

    whole = load_whole_pooled(args.whole_pooled_npz)
    e3_pool, sub_pool, counts, fallback = load_gard_pooled(proteins, args.e3_hdf5, args.sub_hdf5, whole, args.pooling)
    counts.to_csv(args.out_dir / "gard_selected_residue_counts.csv", index=False)
    fallback.to_csv(args.out_dir / "gard_fallback_proteins.csv", index=False)

    np.savez_compressed(
        args.out_dir / "pooled_gard_embeddings.npz",
        protein_ids=np.array(proteins, dtype=object),
        e3_embeddings=np.stack([e3_pool[p] for p in proteins]).astype(np.float32),
        sub_embeddings=np.stack([sub_pool[p] for p in proteins]).astype(np.float32),
    )

    print(f"building pair features for {len(pairs)} pairs", flush=True)
    X = build_pair_features(pairs, e3_pool, sub_pool)
    np.savez_compressed(args.out_dir / "pair_features_all.npz", X=X, y=y, e3=pairs["E3"].to_numpy(), sub=pairs["SUB"].to_numpy())

    config = {
        "pairs_csv": str(args.pairs_csv),
        "whole_pooled_npz": str(args.whole_pooled_npz),
        "e3_hdf5": str(args.e3_hdf5),
        "sub_hdf5": str(args.sub_hdf5),
        "pooling": args.pooling,
        "pair_feature": "[E3, SUB, abs(E3-SUB), E3*SUB]",
        "n_pairs": int(len(pairs)),
        "n_pos": int(y.sum()),
        "n_neg": int(len(y) - y.sum()),
        "n_proteins": int(len(proteins)),
        "n_features": int(X.shape[1]),
        "seed": SEED,
        "splits": args.splits,
        "models": ["LogisticRegression", "LightGBM_fixed"],
    }
    (args.out_dir / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    pairs.to_csv(args.out_dir / "expanded_pairs_used.csv", index=False)

    rows, pred_rows, overlap_rows = [], [], []
    for split_name, split_defs in make_splits(pairs, y, args.splits, args.n_splits).items():
        for fold, (train_idx, val_idx) in enumerate(split_defs, start=1):
            overlap_rows.append(overlap_stats(pairs, train_idx, val_idx, split_name, fold))
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            for model_name, fitter in [("LogisticRegression", fit_lr), ("LightGBM_fixed", fit_lgbm)]:
                print(f"split={split_name} fold={fold} model={model_name}", flush=True)
                prob = fitter(X_train, y_train, X_val)
                rows.append(metric_row(y_val, prob, split=split_name, fold=fold, model=model_name))
                fold_pairs = pairs.iloc[val_idx][["E3", "SUB", "label"]].copy()
                fold_pairs["split"] = split_name
                fold_pairs["fold"] = fold
                fold_pairs["model"] = model_name
                fold_pairs["prob"] = prob
                pred_rows.append(fold_pairs)

            pd.DataFrame(rows).to_csv(args.out_dir / "metrics.csv", index=False)
            pd.DataFrame(overlap_rows).to_csv(args.out_dir / "split_overlap_diagnostics.csv", index=False)
            pd.concat(pred_rows, ignore_index=True).to_csv(args.out_dir / "predictions_by_fold.csv", index=False)

    metrics = pd.DataFrame(rows)
    summary = summarize(metrics)
    metrics.to_json(args.out_dir / "metrics.json", orient="records", indent=2)
    summary.to_csv(args.out_dir / "metrics_summary.csv", index=False)

    report = [
        "# GARD-selected ESM2 pooling baseline",
        "",
        "Frozen ESM2 layer-33 residue embeddings were pooled only over MetaESI/GARD-selected regions.",
        "No GAT, contact-map model, local Transformer, decoder, or meta-learning was used.",
        "",
        f"- Pairs: {len(pairs)} ({int(y.sum())} positive, {int(len(y)-y.sum())} negative)",
        f"- Proteins: {len(proteins)}",
        f"- Pooling: {args.pooling}",
        f"- Pair feature dimension: {X.shape[1]}",
        f"- Fallback events: {len(fallback)}",
        "",
        "## Metrics Summary",
        "",
        "```text",
        summary.to_string(index=False),
        "```",
        "",
        "Fallback proteins are recorded in `gard_fallback_proteins.csv`.",
    ]
    (args.out_dir / "report.md").write_text("\n".join(report), encoding="utf-8")


if __name__ == "__main__":
    main()
