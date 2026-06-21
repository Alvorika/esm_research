#!/usr/bin/env python3
"""Random residue-count matched pooling baseline for the MetaESI audit.

This is a control for the GARD-selected pooling baseline. Instead of selecting
residues by GARD, it randomly samples the same number of residue-level ESM2
vectors before pooling. The purpose is to test whether performance comes from
region identity or mostly from reducing/pooling a comparable number of tokens.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run_gard_selected_pooling_baseline import (
    SEED,
    build_pair_features,
    fit_lgbm,
    load_whole_pooled,
    make_splits,
    metric_row,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
DEFAULT_PAIRS = ROOT / "outputs/prepared_dataset_audit/expanded_pairs_1pos_2neg.csv"
DEFAULT_COUNTS = ROOT / "outputs/gard_selected_pooling_baseline_pdb_v6_pae_v6_required/gard_selected_residue_counts.csv"
DEFAULT_GARD_POOLED = ROOT / "outputs/gard_selected_pooling_baseline_pdb_v6_pae_v6_required/pooled_gard_embeddings.npz"
DEFAULT_WHOLE = ROOT / "outputs/esm2_mean_autogluon_2026-06-09/pooled_protein_embeddings.npz"
DEFAULT_ESM_DIR = Path("/workspace/MetaESI/data/human/esm2")
DEFAULT_OUT = ROOT / "outputs/random_count_matched_pooling_baseline_pdb_v6_pae_v6_required"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pairs_csv", type=Path, default=DEFAULT_PAIRS)
    p.add_argument("--counts_csv", type=Path, default=DEFAULT_COUNTS)
    p.add_argument("--gard_pooled_npz", type=Path, default=DEFAULT_GARD_POOLED)
    p.add_argument("--whole_pooled_npz", type=Path, default=DEFAULT_WHOLE)
    p.add_argument("--esm_dir", type=Path, default=DEFAULT_ESM_DIR)
    p.add_argument("--out_dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--n_splits", type=int, default=5)
    p.add_argument("--splits", nargs="+", default=["row"], choices=["row", "E3-cold", "SUB-cold"])
    p.add_argument("--row_random_seeds", nargs="+", type=int, default=[42])
    p.add_argument("--cold_random_seeds", nargs="+", type=int, default=[])
    p.add_argument("--save_intermediates", action="store_true")
    p.add_argument("--no_cache_residue_embeddings", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--lr_n_jobs", type=int, default=1)
    p.add_argument(
        "--modes",
        nargs="+",
        choices=["random_e3", "random_sub", "random_both"],
        default=["random_e3", "random_sub", "random_both"],
    )
    return p.parse_args()


def fit_lr_lowmem(X_train, y_train, X_val, n_jobs: int):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            solver="lbfgs",
            class_weight="balanced",
            n_jobs=n_jobs,
            random_state=SEED,
        ),
    )
    model.fit(X_train, y_train)
    return model.predict_proba(X_val)[:, 1]


def stable_seed(*parts: str) -> int:
    text = "::".join(str(x) for x in parts)
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**32)


def load_gard_pooled(path: Path) -> tuple[list[str], dict[str, np.ndarray], dict[str, np.ndarray]]:
    z = np.load(path, allow_pickle=True)
    proteins = [str(x) for x in z["protein_ids"]]
    e3 = {pid: emb.astype(np.float32) for pid, emb in zip(proteins, z["e3_embeddings"])}
    sub = {pid: emb.astype(np.float32) for pid, emb in zip(proteins, z["sub_embeddings"])}
    return proteins, e3, sub


def load_residue_embedding(esm_dir: Path, protein_id: str) -> np.ndarray:
    pt = torch.load(esm_dir / f"{protein_id}.pt", map_location="cpu")
    emb = pt["representations"][33]
    if hasattr(emb, "numpy"):
        emb = emb.numpy()
    emb = np.asarray(emb, dtype=np.float32)
    if emb.ndim != 2 or emb.shape[1] != 1280:
        raise ValueError(f"{protein_id}: expected [L, 1280] ESM matrix, got {emb.shape}")
    return emb


def random_mean_pool(
    esm_dir: Path,
    protein_id: str,
    count: int,
    role: str,
    whole: dict[str, np.ndarray],
    sample_seed: int,
    residue_cache: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, dict]:
    """Sample count residues without replacement and mean-pool them.

    If GARD had no usable region for this role, the matched count is zero in the
    counts table. In that case we intentionally mirror the GARD baseline's
    behavior and use the whole-protein fallback embedding.
    """
    if count <= 0:
        return whole[protein_id].astype(np.float32), {
            "protein_id": protein_id,
            "role": role,
            "random_seed": int(sample_seed),
            "requested_count": int(count),
            "sampled_count": 0,
            "source": "whole_fallback_zero_count",
        }

    if residue_cache is not None:
        if protein_id not in residue_cache:
            residue_cache[protein_id] = load_residue_embedding(esm_dir, protein_id)
        emb = residue_cache[protein_id]
    else:
        emb = load_residue_embedding(esm_dir, protein_id)
    sample_n = min(int(count), int(emb.shape[0]))
    rng = np.random.default_rng(stable_seed(SEED, sample_seed, role, protein_id, sample_n))
    idx = rng.choice(emb.shape[0], size=sample_n, replace=False)
    return emb[idx].mean(axis=0).astype(np.float32), {
        "protein_id": protein_id,
        "role": role,
        "random_seed": int(sample_seed),
        "requested_count": int(count),
        "sampled_count": int(sample_n),
        "source": "random_residue_mean",
    }


def build_mode_pools(
    mode: str,
    proteins: list[str],
    counts: pd.DataFrame,
    gard_e3: dict[str, np.ndarray],
    gard_sub: dict[str, np.ndarray],
    whole: dict[str, np.ndarray],
    esm_dir: Path,
    sample_seed: int,
    residue_cache: dict[str, np.ndarray] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], pd.DataFrame]:
    count_by_id = counts.set_index("protein_id")
    e3_pool, sub_pool, rows = {}, {}, []

    for pid in proteins:
        row = count_by_id.loc[pid]

        if mode in {"random_e3", "random_both"}:
            e3_pool[pid], meta = random_mean_pool(
                esm_dir,
                pid,
                int(row["e3_selected_residue_count"]),
                "E3",
                whole,
                sample_seed,
                residue_cache,
            )
            meta["mode"] = mode
            rows.append(meta)
        else:
            e3_pool[pid] = gard_e3[pid]

        if mode in {"random_sub", "random_both"}:
            sub_pool[pid], meta = random_mean_pool(
                esm_dir,
                pid,
                int(row["sub_selected_residue_count"]),
                "SUB",
                whole,
                sample_seed,
                residue_cache,
            )
            meta["mode"] = mode
            rows.append(meta)
        else:
            sub_pool[pid] = gard_sub[pid]

    return e3_pool, sub_pool, pd.DataFrame(rows)


def seeds_for_split(split: str, row_seeds: list[int], cold_seeds: list[int]) -> list[int]:
    if split == "row":
        return row_seeds
    return cold_seeds


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pairs = pd.read_csv(args.pairs_csv)
    pairs["E3"] = pairs["E3"].astype(str)
    pairs["SUB"] = pairs["SUB"].astype(str)
    y = pairs["label"].astype(int).to_numpy()
    proteins = sorted(set(pairs["E3"]) | set(pairs["SUB"]))

    counts = pd.read_csv(args.counts_csv)
    counts["protein_id"] = counts["protein_id"].astype(str)
    missing_counts = sorted(set(proteins) - set(counts["protein_id"]))
    if missing_counts:
        raise ValueError(f"Missing count rows for {len(missing_counts)} proteins: {missing_counts[:10]}")

    whole = load_whole_pooled(args.whole_pooled_npz)
    _, gard_e3, gard_sub = load_gard_pooled(args.gard_pooled_npz)
    missing_whole = sorted(set(proteins) - set(whole))
    missing_gard = sorted(set(proteins) - set(gard_e3) | (set(proteins) - set(gard_sub)))
    if missing_whole or missing_gard:
        raise ValueError(f"Missing embeddings: whole={missing_whole[:10]} gard={missing_gard[:10]}")

    config = {
        "pairs_csv": str(args.pairs_csv),
        "counts_csv": str(args.counts_csv),
        "gard_pooled_npz": str(args.gard_pooled_npz),
        "whole_pooled_npz": str(args.whole_pooled_npz),
        "esm_dir": str(args.esm_dir),
        "modes": args.modes,
        "splits": args.splits,
        "row_random_seeds": args.row_random_seeds,
        "cold_random_seeds": args.cold_random_seeds,
        "n_splits": args.n_splits,
        "n_pairs": int(len(pairs)),
        "n_pos": int(y.sum()),
        "n_neg": int(len(y) - y.sum()),
        "n_proteins": int(len(proteins)),
        "seed": SEED,
        "models": ["LogisticRegression", "LightGBM_fixed"],
        "pair_feature": "[E3, SUB, abs(E3-SUB), E3*SUB]",
    }
    (args.out_dir / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    pairs.to_csv(args.out_dir / "expanded_pairs_used.csv", index=False)

    all_metrics, all_predictions, all_sampling = [], [], []
    completed = set()
    metrics_path = args.out_dir / "metrics.csv"
    predictions_path = args.out_dir / "predictions_by_fold.csv"
    if args.resume and metrics_path.exists():
        existing_metrics = pd.read_csv(metrics_path)
        all_metrics = existing_metrics.to_dict("records")
        for row in all_metrics:
            completed.add(
                (
                    row["split"],
                    int(row["random_seed"]),
                    row["mode"],
                    int(row["fold"]),
                    row["model"],
                )
            )
        print(f"resuming with {len(completed)} completed fold/model results", flush=True)
    if args.resume and predictions_path.exists():
        all_predictions = [pd.read_csv(predictions_path)]

    residue_cache = None if args.no_cache_residue_embeddings else {}
    split_defs = make_splits(pairs, y, args.splits, args.n_splits)

    for split_name in args.splits:
        split_seeds = seeds_for_split(split_name, args.row_random_seeds, args.cold_random_seeds)
        if not split_seeds:
            print(f"split={split_name} has no random seeds; skipping", flush=True)
            continue

        for random_seed in split_seeds:
            for mode in args.modes:
                expected_keys = {
                    (split_name, int(random_seed), mode, int(fold), model_name)
                    for fold in range(1, args.n_splits + 1)
                    for model_name in ["LogisticRegression", "LightGBM_fixed"]
                }
                if expected_keys.issubset(completed):
                    print(f"split={split_name} random_seed={random_seed} mode={mode} already complete; skipping", flush=True)
                    continue

                print(f"split={split_name} random_seed={random_seed} mode={mode} building random/count-matched pools", flush=True)
                e3_pool, sub_pool, sampling = build_mode_pools(
                    mode,
                    proteins,
                    counts,
                    gard_e3,
                    gard_sub,
                    whole,
                    args.esm_dir,
                    random_seed,
                    residue_cache,
                )
                sampling["split"] = split_name
                sampling.to_csv(args.out_dir / f"sampling_{split_name}_{random_seed}_{mode}.csv", index=False)
                all_sampling.append(sampling)

                if args.save_intermediates:
                    np.savez_compressed(
                        args.out_dir / f"pooled_embeddings_{split_name}_{random_seed}_{mode}.npz",
                        protein_ids=np.array(proteins, dtype=object),
                        e3_embeddings=np.stack([e3_pool[p] for p in proteins]).astype(np.float32),
                        sub_embeddings=np.stack([sub_pool[p] for p in proteins]).astype(np.float32),
                    )

                print(f"split={split_name} random_seed={random_seed} mode={mode} building pair features", flush=True)
                X = build_pair_features(pairs, e3_pool, sub_pool)
                if args.save_intermediates:
                    np.savez_compressed(
                        args.out_dir / f"pair_features_{split_name}_{random_seed}_{mode}.npz",
                        X=X,
                        y=y,
                        e3=pairs["E3"].to_numpy(),
                        sub=pairs["SUB"].to_numpy(),
                    )

                for fold, (train_idx, val_idx) in enumerate(split_defs[split_name], start=1):
                    X_train, X_val = X[train_idx], X[val_idx]
                    y_train, y_val = y[train_idx], y[val_idx]
                    for model_name in ["LogisticRegression", "LightGBM_fixed"]:
                        key = (split_name, int(random_seed), mode, int(fold), model_name)
                        if key in completed:
                            continue
                        print(
                            f"split={split_name} random_seed={random_seed} mode={mode} fold={fold} model={model_name}",
                            flush=True,
                        )
                        if model_name == "LogisticRegression":
                            prob = fit_lr_lowmem(X_train, y_train, X_val, args.lr_n_jobs)
                        else:
                            prob = fit_lgbm(X_train, y_train, X_val)
                        all_metrics.append(
                            metric_row(
                                y_val,
                                prob,
                                mode=mode,
                                split=split_name,
                                random_seed=random_seed,
                                fold=fold,
                                model=model_name,
                            )
                        )
                        pred = pairs.iloc[val_idx][["E3", "SUB", "label"]].copy()
                        pred["mode"] = mode
                        pred["split"] = split_name
                        pred["random_seed"] = random_seed
                        pred["fold"] = fold
                        pred["model"] = model_name
                        pred["prob"] = prob
                        all_predictions.append(pred)

                        pd.DataFrame(all_metrics).to_csv(args.out_dir / "metrics.csv", index=False)
                        pd.concat(all_predictions, ignore_index=True).to_csv(
                            args.out_dir / "predictions_by_fold.csv", index=False
                        )

    metrics = pd.DataFrame(all_metrics)
    summary = (
        metrics.groupby(["mode", "split", "model"], as_index=False)
        .agg(
            random_seeds=("random_seed", "nunique"),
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
        .sort_values(["mode", "auprc_mean"], ascending=[True, False])
    )
    seed_summary = (
        metrics.groupby(["mode", "split", "random_seed", "model"], as_index=False)
        .agg(
            folds=("fold", "count"),
            auroc_mean=("auroc", "mean"),
            auprc_mean=("auprc", "mean"),
            accuracy_mean=("accuracy", "mean"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            f1_mean=("f1", "mean"),
            mcc_mean=("mcc", "mean"),
        )
        .sort_values(["split", "random_seed", "mode", "model"])
    )
    metrics.to_json(args.out_dir / "metrics.json", orient="records", indent=2)
    summary.to_csv(args.out_dir / "metrics_summary.csv", index=False)
    seed_summary.to_csv(args.out_dir / "metrics_by_random_seed.csv", index=False)
    sampling_files = sorted(args.out_dir.glob("sampling_*.csv"))
    sampling_files = [p for p in sampling_files if p.name != "sampling_all_modes.csv"]
    if sampling_files:
        pd.concat((pd.read_csv(p) for p in sampling_files), ignore_index=True).to_csv(
            args.out_dir / "sampling_all_modes.csv", index=False
        )

    report = [
        "# Random count-matched ESM2 pooling baseline",
        "",
        "Residue-level ESM2 layer-33 embeddings were randomly sampled before mean pooling.",
        "The sampled residue count matches the corresponding v6 GARD-selected count per protein and role.",
        "Evaluation uses the requested split/seed plan.",
        "",
        f"- Pairs: {len(pairs)} ({int(y.sum())} positive, {int(len(y)-y.sum())} negative)",
        f"- Proteins: {len(proteins)}",
        f"- Splits: {', '.join(args.splits)}",
        f"- Modes: {', '.join(args.modes)}",
        f"- Row random seeds: {args.row_random_seeds}",
        f"- Cold random seeds: {args.cold_random_seeds}",
        "",
        "## Metrics Summary",
        "",
        "```text",
        summary.to_string(index=False),
        "```",
    ]
    (args.out_dir / "report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"wrote {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
