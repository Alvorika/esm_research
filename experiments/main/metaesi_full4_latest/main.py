#!/usr/bin/env python3
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from autogluon.tabular import TabularPredictor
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
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm


DEFAULT_DATASET = "/workspace/data/MetaESI/data/human/dataset/dataset.csv"
DEFAULT_EMBEDDINGS = "/workspace/data/MetaESI/data/human/esm2"
DEFAULT_OUTPUT = "/workspace/baseline/mvp/outputs/esm2_mean_autogluon"
DEFAULT_SEED = 666
MIN_WORKSPACE_FREE_GIB = 10


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Minimal frozen ESM2 baseline: expand MetaESI dataset.csv to 1:2 "
            "positive/negative pairs, mean-pool per-protein ESM embeddings, "
            "and train AutoGluon."
        )
    )
    parser.add_argument("--dataset_csv", default=DEFAULT_DATASET)
    parser.add_argument("--embedding_dir", default=DEFAULT_EMBEDDINGS)
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--valid_size", type=float, default=0.1)
    parser.add_argument("--autogluon_time_limit", type=int, default=1800)
    parser.add_argument("--skip_autogluon", action="store_true")
    parser.add_argument(
        "--lr_verbose",
        type=int,
        default=1,
        help="Verbosity passed to sklearn LogisticRegression. Use 0 for quiet runs.",
    )
    parser.add_argument(
        "--max_rows",
        type=int,
        default=None,
        help="Optional debugging cap after 1:2 expansion. Keeps class balance approximately by taking head rows.",
    )
    return parser.parse_args()


def log_stage(message):
    """Print a timestamped stage marker that is visible in long command-line runs."""
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def require_workspace_space(path="/workspace", min_free_gib=MIN_WORKSPACE_FREE_GIB):
    """Fail early before writing model artifacts if the shared workspace is nearly full."""
    free_gib = shutil.disk_usage(path).free / 1024**3
    if free_gib < min_free_gib:
        raise RuntimeError(f"Stopping: only {free_gib:.2f} GiB free in {path}, below {min_free_gib} GiB.")
    return free_gib


def expand_metaesi_dataset(dataset_csv):
    """Convert MetaESI's compact dataset format into explicit binary pairs.

    MetaESI stores each curated E3-substrate positive pair together with two matched
    negative partners: one random substrate for the same E3 and one random E3 for the
    same substrate. Expanding this row-wise preserves the paper's 1:2 positive/negative
    construction instead of inventing a new negative sampling scheme.
    """
    df = pd.read_csv(dataset_csv)
    required = ["E3", "SUB", "SUB_random", "E3_random"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {dataset_csv}: {missing}")

    # Positive sample: original E3-substrate interaction.
    pos = df[["E3", "SUB"]].copy()
    pos["label"] = 1
    pos["negative_type"] = "positive"

    # Negative sample type 1: keep E3 fixed, replace substrate.
    neg_sub = df[["E3", "SUB_random"]].rename(columns={"SUB_random": "SUB"}).copy()
    neg_sub["label"] = 0
    neg_sub["negative_type"] = "substrate_random"

    # Negative sample type 2: keep substrate fixed, replace E3.
    neg_e3 = df[["E3_random", "SUB"]].rename(columns={"E3_random": "E3"}).copy()
    neg_e3["label"] = 0
    neg_e3["negative_type"] = "e3_random"

    pairs = pd.concat([pos, neg_sub, neg_e3], ignore_index=True)
    pairs["E3"] = pairs["E3"].astype(str)
    pairs["SUB"] = pairs["SUB"].astype(str)
    return pairs


def split_pairs(pairs, seed, test_size, valid_size):
    """Create a reproducible train/valid/test split for this baseline.

    The downloaded MetaESI archive does not include explicit split files. We therefore
    save `split_assignments.csv` in the output directory so every baseline run can be
    reproduced and audited later.
    """
    stratify_all = pairs["label"] if pairs["label"].value_counts().min() >= 2 else None
    train_valid, test = train_test_split(
        pairs,
        test_size=test_size,
        random_state=seed,
        stratify=stratify_all,
    )
    valid_fraction = valid_size / (1.0 - test_size)
    stratify_train_valid = (
        train_valid["label"] if train_valid["label"].value_counts().min() >= 2 else None
    )
    train, valid = train_test_split(
        train_valid,
        test_size=valid_fraction,
        random_state=seed,
        stratify=stratify_train_valid,
    )
    return train.reset_index(drop=True), valid.reset_index(drop=True), test.reset_index(drop=True)


def embedding_path(embedding_dir, protein_id):
    return Path(embedding_dir) / f"{protein_id}.pt"


def find_missing_embeddings(pairs, embedding_dir):
    proteins = sorted(set(pairs["E3"]).union(set(pairs["SUB"])))
    missing = [pid for pid in proteins if not embedding_path(embedding_dir, pid).exists()]
    return proteins, missing


def extract_layer33(obj):
    """Read the exact ESM2 representation emitted by MetaESI's run_ESM2.py.

    Expected file shape is a torch-saved dict with `representations[33]`, generated by:
    `esm2_t33_650M_UR50D --repr_layers 33 --include per_tok`.
    """
    if isinstance(obj, dict) and "representations" in obj:
        reps = obj["representations"]
        if 33 in reps:
            return reps[33]
        if "33" in reps:
            return reps["33"]
        if len(reps) == 1:
            return next(iter(reps.values()))
    if torch.is_tensor(obj):
        return obj
    raise ValueError("Expected an ESM2 .pt file with representations[33].")


def mean_pool_embeddings(proteins, embedding_dir):
    """Load residue-level ESM2 embeddings and freeze them via mean pooling.

    This is the intentionally simple representation under test: one 1280-d vector per
    protein, with no GARD masking, no contact map, and no learned sequence/structure
    encoder before the tabular classifier.
    """
    pooled = {}
    for protein_id in tqdm(proteins, desc="Pooling ESM2 embeddings", unit="protein"):
        obj = torch.load(embedding_path(embedding_dir, protein_id), map_location="cpu")
        residue_embeddings = extract_layer33(obj).detach().cpu().float()
        if residue_embeddings.ndim != 2 or residue_embeddings.shape[1] != 1280:
            raise ValueError(f"{protein_id}: expected [L, 1280], got {tuple(residue_embeddings.shape)}")
        pooled[protein_id] = residue_embeddings.mean(dim=0).numpy().astype(np.float32)
    return pooled


def make_pair_features(pairs, pooled, desc="Building pair features"):
    """Build the standard pairwise tabular feature block.

    `[E3, SUB, abs(E3-SUB), E3*SUB]` is a common PPI tabular baseline construction:
    concatenation preserves each protein identity, absolute difference captures distance,
    and product captures coordinate-wise similarity/interactions.
    """
    e3_ids = pairs["E3"].tolist()
    sub_ids = pairs["SUB"].tolist()
    e3 = np.stack([pooled[pid] for pid in tqdm(e3_ids, desc=f"{desc}: E3", unit="pair", leave=False)]).astype(np.float32)
    sub = np.stack([pooled[pid] for pid in tqdm(sub_ids, desc=f"{desc}: SUB", unit="pair", leave=False)]).astype(np.float32)
    x = np.concatenate([e3, sub, np.abs(e3 - sub), e3 * sub], axis=1).astype(np.float32)
    y = pairs["label"].astype(int).to_numpy()
    return x, y


def metrics(y_true, y_prob):
    y_pred = (y_prob >= 0.5).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    out = {
        "n": int(len(y_true)),
        "auroc": safe_metric(roc_auc_score, y_true, y_prob),
        "auprc": safe_metric(average_precision_score, y_true, y_prob),
        "accuracy": safe_metric(accuracy_score, y_true, y_pred),
        "balanced_accuracy": safe_metric(balanced_accuracy_score, y_true, y_pred),
        "f1": safe_metric(f1_score, y_true, y_pred),
        "mcc": safe_metric(matthews_corrcoef, y_true, y_pred),
        "confusion_matrix": cm.tolist(),
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
    }
    return out


def safe_metric(func, y_true, y_score):
    try:
        return float(func(y_true, y_score))
    except Exception:
        return None


def save_split(output_dir, name, pairs, x, y):
    pairs.to_csv(output_dir / f"pairs_{name}.csv", index=False)
    np.savez_compressed(output_dir / f"features_{name}.npz", X=x, y=y)


def save_predictions(output_dir, name, model_name, pairs, y_prob):
    pred = pairs[["E3", "SUB", "label", "negative_type"]].copy()
    pred["model"] = model_name
    pred["probability"] = y_prob
    pred["prediction"] = (y_prob >= 0.5).astype(int)
    pred.to_csv(output_dir / f"predictions_{model_name}_{name}.csv", index=False)


def train_logistic_regression(x_train, y_train, seed, verbose=1):
    """Transparent linear baseline alongside AutoGluon."""
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "lr",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=seed,
                    verbose=verbose,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    return model


def autogluon_frame(x, y=None):
    frame = pd.DataFrame(x, columns=[f"f{i}" for i in range(x.shape[1])])
    if y is not None:
        frame["label"] = y
    return frame


def write_report(output_dir, args, free_gib, pairs, splits, metric_rows, autogluon_status, elapsed):
    lines = [
        "# ESM2 Mean-Pooled AutoGluon MVP",
        "",
        "## Setup",
        f"- Dataset: `{args.dataset_csv}`",
        f"- Embedding dir: `{args.embedding_dir}`",
        f"- Output dir: `{args.output_dir}`",
        f"- Seed: `{args.seed}`",
        f"- Workspace free at start: {free_gib:.2f} GiB",
        f"- Elapsed: {elapsed:.1f} seconds",
        "",
        "## Feature Design",
        "- Protein vector: mean pooling over frozen ESM2 layer-33 residue embeddings.",
        "- Pair vector: `[E3, SUB, abs(E3-SUB), E3*SUB]`.",
        "- No GARD, contact maps, GAT, Transformer, interface decoder, or meta-learning.",
        "",
        "## Dataset",
        f"- Expanded pairs: {len(pairs)}",
        f"- Positives: {int((pairs['label'] == 1).sum())}",
        f"- Negatives: {int((pairs['label'] == 0).sum())}",
        f"- Train/valid/test: {len(splits['train'][0])}/{len(splits['valid'][0])}/{len(splits['test'][0])}",
        "",
        "## AutoGluon",
        f"- Status: {autogluon_status}",
        "",
        "## Metrics",
        "",
    ]
    for row in metric_rows:
        lines += [
            f"### {row['model']} / {row['split']}",
            f"- AUROC: {row['auroc']}",
            f"- AUPRC: {row['auprc']}",
            f"- Accuracy: {row['accuracy']}",
            f"- Balanced accuracy: {row['balanced_accuracy']}",
            f"- F1: {row['f1']}",
            f"- MCC: {row['mcc']}",
            f"- Confusion matrix [[TN, FP], [FN, TP]]: {row['confusion_matrix']}",
            "",
        ]
    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    t0 = time.perf_counter()
    args = parse_args()
    free_gib = require_workspace_space()
    log_stage(f"Workspace free space: {free_gib:.2f} GiB")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Recreate MetaESI's 1:2 pair table from the downloaded compact dataset.
    log_stage(f"Loading and expanding dataset: {args.dataset_csv}")
    pairs = expand_metaesi_dataset(args.dataset_csv)
    if args.max_rows is not None:
        pairs = pairs.head(args.max_rows).copy()

    # 2. Stop before training if any required frozen ESM2 embedding is absent.
    log_stage(f"Checking required embedding files in: {args.embedding_dir}")
    proteins, missing = find_missing_embeddings(pairs, args.embedding_dir)
    if missing:
        pd.DataFrame(
            {"protein_id": missing, "expected_path": [str(embedding_path(args.embedding_dir, x)) for x in missing]}
        ).to_csv(output_dir / "missing_embeddings.csv", index=False)
        raise RuntimeError(f"Missing {len(missing)} ESM embedding files. See {output_dir / 'missing_embeddings.csv'}")

    # 3. Split once and save the assignment to make this generated split auditable.
    log_stage("Creating train/valid/test split")
    train_pairs, valid_pairs, test_pairs = split_pairs(pairs, args.seed, args.test_size, args.valid_size)
    split_assignments = pd.concat(
        [
            train_pairs.assign(split="train"),
            valid_pairs.assign(split="valid"),
            test_pairs.assign(split="test"),
        ],
        ignore_index=True,
    )
    split_assignments.to_csv(output_dir / "split_assignments.csv", index=False)

    # 4. Convert variable-length residue embeddings into fixed-length protein vectors.
    log_stage(f"Mean-pooling {len(proteins)} protein embedding files")
    pooled = mean_pool_embeddings(proteins, args.embedding_dir)
    np.savez_compressed(
        output_dir / "pooled_protein_embeddings.npz",
        protein_ids=np.array(proteins, dtype=object),
        embeddings=np.stack([pooled[x] for x in proteins]).astype(np.float32),
    )

    # 5. Materialize pair feature matrices so AutoGluon and LR use identical inputs.
    log_stage("Constructing pair feature matrices")
    splits = {
        "train": (train_pairs, *make_pair_features(train_pairs, pooled, "Train features")),
        "valid": (valid_pairs, *make_pair_features(valid_pairs, pooled, "Valid features")),
        "test": (test_pairs, *make_pair_features(test_pairs, pooled, "Test features")),
    }
    for name, (split_pairs_df, x, y) in tqdm(splits.items(), desc="Saving split feature files", unit="split"):
        save_split(output_dir, name, split_pairs_df, x, y)

    metric_rows = []
    # 6. Fit the transparent baseline first; this is useful when AutoGluon overfits or fails.
    log_stage("Training LogisticRegression baseline")
    lr = train_logistic_regression(splits["train"][1], splits["train"][2], args.seed, args.lr_verbose)
    joblib.dump(lr, output_dir / "logistic_regression.joblib")
    for name, (split_pairs_df, x, y) in tqdm(splits.items(), desc="Evaluating LogisticRegression", unit="split"):
        y_prob = lr.predict_proba(x)[:, 1]
        save_predictions(output_dir, name, "logistic_regression", split_pairs_df, y_prob)
        row = metrics(y, y_prob)
        row.update({"model": "logistic_regression", "split": name})
        metric_rows.append(row)

    autogluon_status = "skipped"
    if not args.skip_autogluon:
        # 7. Let AutoGluon select a tabular model family under the same frozen features.
        log_stage("Preparing AutoGluon tables")
        ag_train = autogluon_frame(splits["train"][1], splits["train"][2])
        valid_has_both_classes = pd.Series(splits["valid"][2]).nunique() == 2
        ag_valid = autogluon_frame(splits["valid"][1], splits["valid"][2]) if valid_has_both_classes else None
        predictor = TabularPredictor(
            label="label",
            problem_type="binary",
            eval_metric="roc_auc",
            path=str(output_dir / "autogluon"),
        )
        log_stage(f"Training AutoGluon TabularPredictor for up to {args.autogluon_time_limit} seconds")
        predictor.fit(
            train_data=ag_train,
            tuning_data=ag_valid,
            time_limit=args.autogluon_time_limit,
            presets="medium_quality",
            verbosity=2,
        )
        autogluon_status = "trained"
        for name, (split_pairs_df, x, y) in tqdm(splits.items(), desc="Evaluating AutoGluon", unit="split"):
            y_prob = predictor.predict_proba(autogluon_frame(x), as_multiclass=False).to_numpy()
            save_predictions(output_dir, name, "autogluon", split_pairs_df, y_prob)
            row = metrics(y, y_prob)
            row.update({"model": "autogluon", "split": name})
            metric_rows.append(row)

    log_stage("Saving metrics and markdown report")
    pd.DataFrame(metric_rows).to_csv(output_dir / "metrics.csv", index=False)
    (output_dir / "metrics.json").write_text(json.dumps(metric_rows, indent=2), encoding="utf-8")
    (output_dir / "run_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    elapsed = time.perf_counter() - t0
    write_report(output_dir, args, free_gib, pairs, splits, metric_rows, autogluon_status, elapsed)
    print(f"Done: {output_dir}")
    print(pd.DataFrame(metric_rows)[["model", "split", "auroc", "auprc", "accuracy", "balanced_accuracy", "f1", "mcc"]])


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
