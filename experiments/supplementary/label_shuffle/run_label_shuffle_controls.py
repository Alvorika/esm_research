#!/usr/bin/env python3
"""Add train-label-shuffle controls for MetaESI, DeepGNHV, and SAGEPhos.

Definition used here:
- keep train/valid/test rows and features unchanged;
- shuffle training labels only with a fixed seed;
- train a simple fixed linear classifier;
- evaluate on the original, unshuffled test labels.

These are diagnostic sanity controls, not replacement baselines.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler


ROOT = Path("/workspace/article/stage1_preprint/stage1_clean_completion_and_figures")
OUT = Path("/workspace/baseline/stage1_preprint_controls/label_shuffle_controls")
PRED = OUT / "predictions"
CONFIG = OUT / "configs"
LOGS = OUT / "logs"
UNIFIED = ROOT / "unified"
FIG_SRC = ROOT / "figure_source_tables"
FIG_DIR = ROOT / "figures"

SEED = 42


@dataclass
class Result:
    task: str
    experiment_id: str
    control_type: str
    feature_set: str
    representation: str
    classifier_or_head: str
    split_name: str
    split_unit: str
    train_n: int
    valid_n: int | None
    test_n: int
    positive_rate_train: float
    positive_rate_valid: float | None
    positive_rate_test: float
    AUROC: float
    AUPRC: float
    Accuracy: float
    Balanced_Accuracy: float
    F1: float
    MCC: float
    seed: int
    source_file: str
    command: str
    notes: str
    eligibility: str = "diagnostic-only"
    model_name: str = "label-shuffle fixed linear classifier"
    input_modality: str = "frozen pLM-derived features"
    control_label: str = "label-shuffle"

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        d["project"] = "stage1_preprint"
        d["auroc_sd"] = np.nan
        d["auprc_sd"] = np.nan
        return d


def mkdirs() -> None:
    for p in [OUT, PRED, CONFIG, LOGS, UNIFIED, FIG_SRC, FIG_DIR]:
        p.mkdir(parents=True, exist_ok=True)


def metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    pred = (scores >= threshold).astype(int)
    return {
        "AUROC": float(roc_auc_score(y_true, scores)),
        "AUPRC": float(average_precision_score(y_true, scores)),
        "Accuracy": float(accuracy_score(y_true, pred)),
        "Balanced_Accuracy": float(balanced_accuracy_score(y_true, pred)),
        "F1": float(f1_score(y_true, pred, zero_division=0)),
        "MCC": float(matthews_corrcoef(y_true, pred)),
    }


def shuffled_labels(y: np.ndarray, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.asarray(y, dtype=np.int64).copy()
    rng.shuffle(out)
    return out


def write_predictions(path: Path, ids: pd.DataFrame, y_true: np.ndarray, scores: np.ndarray) -> None:
    df = ids.copy()
    df["label"] = y_true.astype(int)
    df["score"] = scores
    df["pred_label_at_0_5"] = (scores >= 0.5).astype(int)
    df.to_csv(path, index=False)


def balanced_class_weight(y: np.ndarray) -> dict[int, float]:
    counts = np.bincount(y.astype(np.int64), minlength=2)
    return {0: len(y) / (2.0 * counts[0]), 1: len(y) / (2.0 * counts[1])}


def fit_sgd_label_shuffle(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    y_shuf = shuffled_labels(y_train)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    clf = SGDClassifier(
        loss="log_loss",
        class_weight=balanced_class_weight(y_shuf),
        alpha=1e-4,
        max_iter=30,
        tol=1e-3,
        random_state=SEED,
    )
    clf.fit(X_train_s, y_shuf)
    return clf.predict_proba(X_test_s)[:, 1].astype(np.float32)


def run_metaesi() -> Result:
    root = Path("/workspace/baseline/mvp/outputs/esm2_mean_autogluon_2026-06-09")
    train = np.load(root / "features_train.npz")
    test = np.load(root / "features_test.npz")
    X_train = train["X"].astype(np.float32, copy=False)
    y_train = train["y"].astype(np.int64, copy=False)
    X_test = test["X"].astype(np.float32, copy=False)
    y_test = test["y"].astype(np.int64, copy=False)
    scores = fit_sgd_label_shuffle(X_train, y_train, X_test)
    pair_ids = pd.read_csv(root / "pairs_test.csv")[["E3", "SUB", "negative_type"]]
    pred_path = PRED / "metaesi_full4_label_shuffle_test_predictions.csv"
    write_predictions(pred_path, pair_ids, y_test, scores)
    met = metrics(y_test, scores)
    return Result(
        task="MetaESI",
        experiment_id="metaesi_full4_train_label_shuffle_logreg",
        control_type="label-shuffle sanity control",
        feature_set="mvp_full4_label_shuffle",
        representation="whole-protein ESM2 full4 features; train labels shuffled",
        classifier_or_head="SGDClassifier_log_loss",
        split_name="row",
        split_unit="row",
        train_n=len(y_train),
        valid_n=None,
        test_n=len(y_test),
        positive_rate_train=float(y_train.mean()),
        positive_rate_valid=None,
        positive_rate_test=float(y_test.mean()),
        source_file=str(pred_path),
        command="uv run python scripts/run_label_shuffle_controls.py",
        notes="Diagnostic-only. Training labels were shuffled once with seed 42; test labels remained original.",
        seed=SEED,
        **met,
    )


def read_deep_pairs(path: Path, label: int) -> list[tuple[str, str, int]]:
    rows = []
    with path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            p1, p2, *_ = line.rstrip("\n").split("\t")
            rows.append((p1, p2, label))
    return rows


def deep_indexed_pairs(split: str, protein_to_idx: dict[str, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[str, str]]]:
    root = Path("/workspace/DeepGNHV/data/pair_data/VF1")
    raw = read_deep_pairs(root / f"VirusAppear_VF1_{split}_positive_list.txt", 1)
    raw += read_deep_pairs(root / f"VirusAppear_VF1_{split}_negative_list.txt", 0)
    idx1, idx2, labels, names = [], [], [], []
    for p1, p2, label in raw:
        if p1 not in protein_to_idx or p2 not in protein_to_idx:
            continue
        idx1.append(protein_to_idx[p1])
        idx2.append(protein_to_idx[p2])
        labels.append(label)
        names.append((p1, p2))
    return np.asarray(idx1), np.asarray(idx2), np.asarray(labels, dtype=np.int64), names


def full4(table: np.ndarray, idx1: np.ndarray, idx2: np.ndarray) -> np.ndarray:
    a = table[idx1]
    b = table[idx2]
    return np.concatenate([a, b, np.abs(a - b), a * b], axis=1).astype(np.float32)


def iter_batches(n: int, batch_size: int) -> Iterable[np.ndarray]:
    for start in range(0, n, batch_size):
        yield np.arange(start, min(start + batch_size, n))


def run_deepgnhv() -> Result:
    cache = np.load("/workspace/baseline/deepgnhv/tasks/embedding_ml/runs/vf1_embedding_torch/feature_cache/protein_pool_features.npz")
    protein_ids = [str(x) for x in cache["protein_ids"]]
    table = cache["mean"].astype(np.float32, copy=False)
    protein_to_idx = {p: i for i, p in enumerate(protein_ids)}
    tr_i1, tr_i2, y_train, _ = deep_indexed_pairs("Train", protein_to_idx)
    te_i1, te_i2, y_test, test_names = deep_indexed_pairs("Test", protein_to_idx)
    y_shuf = shuffled_labels(y_train)

    scaler = StandardScaler()
    batch_size = 4096
    for b in iter_batches(len(y_train), batch_size):
        scaler.partial_fit(full4(table, tr_i1[b], tr_i2[b]))

    clf = SGDClassifier(loss="log_loss", class_weight=balanced_class_weight(y_shuf), alpha=1e-4, random_state=SEED, max_iter=1, tol=None, learning_rate="optimal")
    classes = np.array([0, 1], dtype=np.int64)
    rng = np.random.default_rng(SEED)
    for _ in range(3):
        order = rng.permutation(len(y_train))
        for b in np.array_split(order, max(1, len(order) // batch_size)):
            Xb = scaler.transform(full4(table, tr_i1[b], tr_i2[b]))
            clf.partial_fit(Xb, y_shuf[b], classes=classes)

    scores = []
    for b in iter_batches(len(y_test), batch_size):
        Xb = scaler.transform(full4(table, te_i1[b], te_i2[b]))
        scores.append(clf.predict_proba(Xb)[:, 1].astype(np.float32))
    scores = np.concatenate(scores)
    pred_path = PRED / "deepgnhv_prott5_full4_label_shuffle_test_predictions.csv"
    ids = pd.DataFrame(test_names, columns=["human_protein", "virus_protein"])
    write_predictions(pred_path, ids, y_test, scores)
    met = metrics(y_test, scores)
    return Result(
        task="DeepGNHV",
        experiment_id="deepgnhv_prott5_full4_train_label_shuffle_sgd",
        control_type="label-shuffle sanity control",
        feature_set="prott5_full4_label_shuffle",
        representation="ProtT5 mean full4 features; train labels shuffled",
        classifier_or_head="SGDClassifier_log_loss",
        split_name="VF1 official",
        split_unit="row/pair",
        train_n=len(y_train),
        valid_n=None,
        test_n=len(y_test),
        positive_rate_train=float(y_train.mean()),
        positive_rate_valid=None,
        positive_rate_test=float(y_test.mean()),
        source_file=str(pred_path),
        command="uv run python scripts/run_label_shuffle_controls.py",
        notes="Diagnostic-only. Streaming fixed SGD logistic classifier; training labels shuffled once with seed 42; test labels remained original.",
        seed=SEED,
        **met,
    )


def load_embedding_npz(path: Path) -> dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    return {str(k): v.astype(np.float32, copy=False) for k, v in zip(data["seq_hashes"], data["embeddings"], strict=True)}


def stack_embeddings(rows: pd.DataFrame, col: str, emb: dict[str, np.ndarray]) -> np.ndarray:
    return np.stack([emb[str(h)] for h in rows[col]]).astype(np.float32)


def sage_b6_matrix(rows: pd.DataFrame, embs: dict[str, dict[str, np.ndarray]]) -> np.ndarray:
    return np.concatenate(
        [
            stack_embeddings(rows, "kin_seq_hash", embs["kinase"]),
            stack_embeddings(rows, "site_seq_hash", embs["site"]),
            stack_embeddings(rows, "sub_seq_hash", embs["substrate"]),
        ],
        axis=1,
    ).astype(np.float32)


def run_sagephos() -> Result:
    rows = pd.read_parquet("/workspace/baseline/sagephos/outputs/prepared/prepared_rows.parquet")
    splits = {s: rows[rows["split"] == s].reset_index(drop=True) for s in ["train", "test"]}
    embs = {
        "kinase": load_embedding_npz(Path("/workspace/baseline/sagephos/outputs/embeddings/esm2_650m_chunkpool/kinase.npz")),
        "site": load_embedding_npz(Path("/workspace/baseline/sagephos/outputs/embeddings/esm2_650m_chunkpool/site.npz")),
        "substrate": load_embedding_npz(Path("/workspace/baseline/sagephos/outputs/embeddings/esm2_650m_chunkpool/substrate.npz")),
    }
    X_train = sage_b6_matrix(splits["train"], embs)
    y_train = splits["train"]["label"].to_numpy(dtype=np.int64)
    X_test = sage_b6_matrix(splits["test"], embs)
    y_test = splits["test"]["label"].to_numpy(dtype=np.int64)
    scores = fit_sgd_label_shuffle(X_train, y_train, X_test)
    pred_path = PRED / "sagephos_b6_combined_label_shuffle_test_predictions.csv"
    ids = splits["test"][["sample_id", "kin_id", "sub_id", "position"]].copy()
    write_predictions(pred_path, ids, y_test, scores)
    met = metrics(y_test, scores)
    return Result(
        task="SAGEPhos",
        experiment_id="sagephos_b6_combined_train_label_shuffle_logreg",
        control_type="label-shuffle sanity control",
        feature_set="B6_combined_label_shuffle",
        representation="B6 combined ESM2 kinase/site/substrate features; train labels shuffled",
        classifier_or_head="SGDClassifier_log_loss",
        split_name="test",
        split_unit="kinase-substrate-site/window row",
        train_n=len(y_train),
        valid_n=None,
        test_n=len(y_test),
        positive_rate_train=float(y_train.mean()),
        positive_rate_valid=None,
        positive_rate_test=float(y_test.mean()),
        source_file=str(pred_path),
        command="uv run python scripts/run_label_shuffle_controls.py",
        notes="Diagnostic-only. Training labels were shuffled once with seed 42; test labels remained original.",
        seed=SEED,
        **met,
    )


def wide_to_long(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in df.iterrows():
        for m in ["AUROC", "AUPRC", "Accuracy", "Balanced_Accuracy", "F1", "MCC"]:
            if m in df and pd.notna(r[m]):
                item = r.to_dict()
                item["metric_name"] = m
                item["metric_value"] = r[m]
                item["metric_direction"] = "higher_is_better"
                rows.append(item)
    return pd.DataFrame(rows)


def update_unified(label_df: pd.DataFrame) -> None:
    label_df.to_csv(UNIFIED / "LABEL_SHUFFLE_RESULTS.csv", index=False)
    label_df.to_csv(OUT / "metrics.csv", index=False)

    wide_path = UNIFIED / "METRICS_WIDE_MAIN.csv"
    main = pd.read_csv(wide_path)
    combined = pd.concat([main, label_df], ignore_index=True, sort=False)
    combined.to_csv(UNIFIED / "METRICS_WIDE_WITH_LABEL_SHUFFLE.csv", index=False)

    diag_path = UNIFIED / "DIAGNOSTIC_ONLY_RESULTS.csv"
    diag = pd.read_csv(diag_path) if diag_path.exists() else pd.DataFrame()
    pd.concat([diag, label_df], ignore_index=True, sort=False).to_csv(diag_path, index=False)

    long_existing = pd.read_csv(UNIFIED / "METRICS_LONG_ALL.csv")
    long_new = wide_to_long(label_df)
    pd.concat([long_existing, long_new], ignore_index=True, sort=False).to_csv(UNIFIED / "METRICS_LONG_ALL_WITH_LABEL_SHUFFLE.csv", index=False)

    source = label_df.copy()
    source.insert(0, "figure", "Fig.S2")
    source["classifier"] = source["classifier_or_head"]
    source["split"] = source["split_name"]
    source = source[
        [
            "figure",
            "task",
            "control_label",
            "feature_set",
            "classifier",
            "split",
            "AUROC",
            "AUPRC",
            "source_file",
            "experiment_id",
            "representation",
            "notes",
        ]
    ]
    source.to_csv(FIG_SRC / "figS2_label_shuffle_controls_source.csv", index=False)


def plot_label_shuffle(label_df: pd.DataFrame) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#F7FBFF",
            "axes.facecolor": "#F7FBFF",
            "axes.edgecolor": "#8CB8D8",
            "axes.labelcolor": "#173A59",
            "xtick.color": "#173A59",
            "ytick.color": "#173A59",
            "text.color": "#173A59",
            "grid.color": "#D8EAF7",
        }
    )
    colors = {"MetaESI": "#9BD3F5", "DeepGNHV": "#4F9FD6", "SAGEPhos": "#1767A8"}
    edge = "#173A59"
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0))
    for ax, metric in zip(axes, ["AUROC", "AUPRC"], strict=True):
        ax.bar(label_df["task"], label_df[metric], color=[colors[t] for t in label_df["task"]], edgecolor=edge, linewidth=0.5)
        ax.set_ylim(0, 1)
        ax.set_title(metric)
        ax.set_ylabel(metric)
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", linewidth=0.6, alpha=0.8)
        for i, v in enumerate(label_df[metric]):
            ax.text(i, min(float(v) + 0.025, 0.98), f"{float(v):.3f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("Train-label-shuffle sanity controls", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "figS2_label_shuffle_controls.png", bbox_inches="tight", dpi=300)
    fig.savefig(FIG_DIR / "figS2_label_shuffle_controls.pdf", bbox_inches="tight")
    plt.close(fig)


def write_report(label_df: pd.DataFrame) -> None:
    now = datetime.now(timezone.utc).isoformat()
    lines = [
        "# Label Shuffle Controls",
        "",
        f"Generated: {now}",
        "",
        "Definition: train labels were shuffled once with seed 42; test labels were kept unchanged. These controls are diagnostic-only sanity checks.",
        "",
        "| task | feature_set | classifier | AUROC | AUPRC | notes |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for _, r in label_df.iterrows():
        lines.append(f"| {r.task} | {r.feature_set} | {r.classifier_or_head} | {r.AUROC:.3f} | {r.AUPRC:.3f} | {r.notes} |")
    lines.extend(
        [
            "",
            "Interpretation: performance near random expectation supports that the evaluated classifiers require a real label-feature association. These controls do not test endpoint leakage, architecture contribution, hard negatives, or biological mechanism.",
        ]
    )
    (OUT / "LABEL_SHUFFLE_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    config = {
        "generated_at_utc": now,
        "seed": SEED,
        "definition": "shuffle training labels only, evaluate on original test labels",
        "outputs": {
            "metrics": str(OUT / "metrics.csv"),
            "unified": str(UNIFIED / "LABEL_SHUFFLE_RESULTS.csv"),
            "figure_source": str(FIG_SRC / "figS2_label_shuffle_controls_source.csv"),
        },
    }
    (CONFIG / "label_shuffle_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


def main() -> None:
    mkdirs()
    results = [run_metaesi(), run_deepgnhv(), run_sagephos()]
    label_df = pd.DataFrame([r.to_dict() for r in results])
    update_unified(label_df)
    plot_label_shuffle(label_df)
    write_report(label_df)
    print(label_df[["task", "feature_set", "classifier_or_head", "AUROC", "AUPRC", "Accuracy", "Balanced_Accuracy", "F1", "MCC", "source_file"]].to_string(index=False))


if __name__ == "__main__":
    main()
