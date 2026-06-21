#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/workspace/baseline/sagephos/src")

from sagephos_baseline.embeddings import load_embedding_npz
from sagephos_baseline.modeling import metrics_from_scores, run_autogluon


AA = list("ACDEFGHIKLMNPQRSTVWY-")
AA_INDEX = {aa: i for i, aa in enumerate(AA)}
AA_GROUPS = {
    "aliphatic": set("AILMV"),
    "aromatic": set("FWY"),
    "polar": set("CNQSTY"),
    "acidic": set("DE"),
    "basic": set("HKR"),
    "small": set("ACDGNPSTV"),
    "proline": set("P"),
    "gap": set("-"),
}
SAGEPHOS_REF = {
    "source": "SAGEPhos arXiv v1 Table 1 warm-start; values are percentages in the paper",
    "url": "https://arxiv.org/html/2502.07384v1",
    "auroc": 0.883,
    "auprc": 0.862,
}


def set_threads(num_cpus: int) -> None:
    for name in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        os.environ[name] = str(num_cpus)


def load_rows(path: Path) -> dict[str, pd.DataFrame]:
    rows = pd.read_parquet(path)
    return {split: rows[rows["split"] == split].reset_index(drop=True) for split in ["train", "valid", "test"]}


def stack_embeddings(rows: pd.DataFrame, kind: str, embeddings: dict[str, dict[str, np.ndarray]]) -> np.ndarray:
    col = {"site": "site_seq_hash", "kinase": "kin_seq_hash", "substrate": "sub_seq_hash"}[kind]
    emb = embeddings[kind]
    return np.stack([emb[str(h)] for h in rows[col]]).astype(np.float32)


def esm_control_matrix(rows: pd.DataFrame, feature_set: str, embeddings: dict[str, dict[str, np.ndarray]]) -> np.ndarray:
    k = stack_embeddings(rows, "kinase", embeddings)
    site = stack_embeddings(rows, "site", embeddings)
    if feature_set == "B4_pairops":
        return np.concatenate([k, site, np.abs(k - site), k * site], axis=1).astype(np.float32)
    if feature_set == "B6_pairops":
        sub = stack_embeddings(rows, "substrate", embeddings)
        return np.concatenate([k, site, sub, np.abs(k - site), k * site], axis=1).astype(np.float32)
    raise ValueError(feature_set)


def onehot_11mer(rows: pd.DataFrame) -> np.ndarray:
    out = np.zeros((len(rows), 11, len(AA)), dtype=np.float32)
    for i, mer in enumerate(rows["11_mer"].astype(str)):
        mer = mer[:11].ljust(11, "-")
        for j, aa in enumerate(mer):
            out[i, j, AA_INDEX.get(aa, AA_INDEX["-"])] = 1.0
    return out.reshape(len(rows), -1)


def aa_property_11mer(rows: pd.DataFrame) -> np.ndarray:
    group_names = list(AA_GROUPS)
    out = np.zeros((len(rows), 11, len(group_names)), dtype=np.float32)
    for i, mer in enumerate(rows["11_mer"].astype(str)):
        mer = mer[:11].ljust(11, "-")
        for j, aa in enumerate(mer):
            for k, name in enumerate(group_names):
                out[i, j, k] = 1.0 if aa in AA_GROUPS[name] else 0.0
    return out.reshape(len(rows), -1)


def kmer_composition(rows: pd.DataFrame) -> np.ndarray:
    dim = len(AA) + len(AA) * len(AA)
    out = np.zeros((len(rows), dim), dtype=np.float32)
    for i, mer in enumerate(rows["11_mer"].astype(str)):
        mer = mer[:11].ljust(11, "-")
        for aa in mer:
            out[i, AA_INDEX.get(aa, AA_INDEX["-"])] += 1.0 / 11.0
        for a, b in zip(mer[:-1], mer[1:]):
            ai = AA_INDEX.get(a, AA_INDEX["-"])
            bi = AA_INDEX.get(b, AA_INDEX["-"])
            out[i, len(AA) + ai * len(AA) + bi] += 1.0 / 10.0
    return out


def group_stats(train: pd.DataFrame, key: str) -> tuple[dict[str, tuple[int, float]], float]:
    global_rate = float(train["label"].mean())
    stats = {}
    grouped = train.groupby(key)["label"].agg(["count", "sum"])
    for idx, row in grouped.iterrows():
        count = int(row["count"])
        pos = float(row["sum"])
        stats[str(idx)] = (count, pos)
    return stats, global_rate


def stat_features_for_split(train: pd.DataFrame, rows: pd.DataFrame, key: str, train_split: bool) -> np.ndarray:
    stats, global_rate = group_stats(train, key)
    values = rows[key].astype(str).to_numpy()
    labels = rows["label"].to_numpy(dtype=np.float32)
    out = np.zeros((len(rows), 4), dtype=np.float32)
    for i, value in enumerate(values):
        count, pos = stats.get(value, (0, 0.0))
        if train_split:
            count = max(count - 1, 0)
            pos = max(pos - labels[i], 0.0)
        rate = pos / count if count > 0 else global_rate
        smooth = (pos + global_rate * 10.0) / (count + 10.0)
        out[i] = [np.log1p(count), count, rate, smooth]
    return out


def degree_prior_features(splits: dict[str, pd.DataFrame]) -> dict[str, np.ndarray]:
    train = splits["train"]
    mats = {}
    for split, rows in splits.items():
        is_train = split == "train"
        mats[split] = np.concatenate(
            [
                stat_features_for_split(train, rows, "kin_id", is_train),
                stat_features_for_split(train, rows, "sub_id", is_train),
                stat_features_for_split(train, rows, "11_mer", is_train),
            ],
            axis=1,
        ).astype(np.float32)
    return mats


def build_feature_matrices(
    feature_set: str,
    splits: dict[str, pd.DataFrame],
    embeddings: dict[str, dict[str, np.ndarray]],
) -> dict[str, np.ndarray]:
    if feature_set in {"B4_pairops", "B6_pairops"}:
        return {split: esm_control_matrix(rows, feature_set, embeddings) for split, rows in splits.items()}
    if feature_set == "site_onehot_11mer":
        return {split: onehot_11mer(rows) for split, rows in splits.items()}
    if feature_set == "site_aa_property":
        return {split: aa_property_11mer(rows) for split, rows in splits.items()}
    if feature_set == "site_kmer_composition":
        return {split: kmer_composition(rows) for split, rows in splits.items()}
    if feature_set == "degree_train_priors":
        return degree_prior_features(splits)
    raise ValueError(feature_set)


def fit_logreg(X_train: np.ndarray, y_train: np.ndarray, X_eval: np.ndarray, n_jobs: int) -> np.ndarray:
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1200, solver="lbfgs", class_weight="balanced", n_jobs=n_jobs, random_state=42),
    )
    model.fit(X_train, y_train)
    return model.predict_proba(X_eval)[:, 1].astype(np.float32)


def save_predictions(path: Path, rows: pd.DataFrame, scores: np.ndarray, feature_set: str, classifier: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "sample_id": rows["sample_id"],
            "label": rows["label"].astype(int),
            "score": scores,
            "prediction": (scores >= 0.5).astype(int),
            "feature_set": feature_set,
            "classifier": classifier,
        }
    ).to_csv(path, index=False)


def run_feature_set(
    feature_set: str,
    splits: dict[str, pd.DataFrame],
    embeddings: dict[str, dict[str, np.ndarray]],
    output_dir: Path,
    classifiers: list[str],
    num_cpus: int,
    logreg_n_jobs: int,
    excluded_model_types: list[str],
) -> tuple[list[dict], list[dict]]:
    X = build_feature_matrices(feature_set, splits, embeddings)
    y = {split: splits[split]["label"].to_numpy(dtype=np.int64) for split in splits}
    valid_rows = []
    test_rows = []
    for classifier in classifiers:
        if classifier == "logreg":
            valid_scores = fit_logreg(X["train"], y["train"], X["valid"], logreg_n_jobs)
            test_scores = fit_logreg(
                np.concatenate([X["train"], X["valid"]], axis=0),
                np.concatenate([y["train"], y["valid"]], axis=0),
                X["test"],
                logreg_n_jobs,
            )
            best_model = "LogisticRegression"
        elif classifier == "autogluon":
            valid_scores, test_scores, best_model = run_autogluon(
                X["train"],
                y["train"],
                X["valid"],
                y["valid"],
                X["test"],
                output_dir / "autogluon_models" / feature_set,
                None,
                "medium_quality",
                num_cpus,
                excluded_model_types,
            )
        else:
            raise ValueError(classifier)
        save_predictions(output_dir / "predictions_test" / f"{feature_set}__{classifier}.csv", splits["test"], test_scores, feature_set, classifier)
        valid_rows.append({"feature_set": feature_set, "classifier": classifier, "best_model": best_model, "split": "valid", **metrics_from_scores(y["valid"], valid_scores)})
        test_rows.append({"feature_set": feature_set, "classifier": classifier, "best_model": best_model, "split": "test", **metrics_from_scores(y["test"], test_scores)})
    return valid_rows, test_rows


def write_report(output_dir: Path, combined_valid: pd.DataFrame, combined_test: pd.DataFrame, new_valid: pd.DataFrame, new_test: pd.DataFrame) -> None:
    lines = [
        "# SAGEPhos Round 2 Control Audit",
        "",
        "## Reference",
        "",
        f"- Reported SAGEPhos warm-start AUROC/AUPRC: {SAGEPHOS_REF['auroc']:.3f}/{SAGEPHOS_REF['auprc']:.3f}",
        f"- Source note: {SAGEPHOS_REF['source']}",
        f"- Source URL: {SAGEPHOS_REF['url']}",
        "",
        "## New Controls - Test",
        "",
        new_test.sort_values("auroc", ascending=False).to_markdown(index=False),
        "",
        "## Combined With B1-B6 - Test",
        "",
        combined_test.sort_values("auroc", ascending=False).to_markdown(index=False),
        "",
        "## New Controls - Validation",
        "",
        new_valid.sort_values("auroc", ascending=False).to_markdown(index=False),
    ]
    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared-rows", default="/workspace/baseline/sagephos/outputs/prepared/prepared_rows.parquet")
    parser.add_argument("--embedding-root", default="/workspace/baseline/sagephos/outputs/embeddings/esm2_650m_chunkpool")
    parser.add_argument("--b1b6-run-dir", default="/workspace/baseline/sagephos/outputs/runs/mvp_esm2_650m_chunkpool_light")
    parser.add_argument("--output-dir", default="/workspace/baseline/sagephos/round2_controls/outputs/controls_light")
    parser.add_argument("--num-cpus", type=int, default=24)
    parser.add_argument("--logreg-n-jobs", type=int, default=24)
    parser.add_argument("--classifiers", nargs="+", default=["logreg", "autogluon"], choices=["logreg", "autogluon"])
    parser.add_argument(
        "--feature-sets",
        nargs="+",
        default=[
            "B4_pairops",
            "B6_pairops",
            "site_onehot_11mer",
            "site_aa_property",
            "site_kmer_composition",
            "degree_train_priors",
        ],
    )
    parser.add_argument("--excluded-model-types", nargs="*", default=["KNN", "NN_TORCH", "FASTAI", "CAT", "XGB"])
    args = parser.parse_args()

    set_threads(args.num_cpus)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    splits = load_rows(Path(args.prepared_rows))
    root = Path(args.embedding_root)
    embeddings = {
        "site": load_embedding_npz(root / "site.npz"),
        "kinase": load_embedding_npz(root / "kinase.npz"),
        "substrate": load_embedding_npz(root / "substrate.npz"),
    }
    (output_dir / "run_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    valid_rows: list[dict] = []
    test_rows: list[dict] = []
    for feature_set in args.feature_sets:
        v, t = run_feature_set(
            feature_set,
            splits,
            embeddings,
            output_dir,
            args.classifiers,
            args.num_cpus,
            args.logreg_n_jobs,
            args.excluded_model_types,
        )
        valid_rows.extend(v)
        test_rows.extend(t)
        pd.DataFrame(valid_rows).to_csv(output_dir / "round2_results_valid_partial.csv", index=False)
        pd.DataFrame(test_rows).to_csv(output_dir / "round2_results_test_partial.csv", index=False)

    new_valid = pd.DataFrame(valid_rows)
    new_test = pd.DataFrame(test_rows)
    new_valid.to_csv(output_dir / "round2_results_valid.csv", index=False)
    new_test.to_csv(output_dir / "round2_results_test.csv", index=False)

    b1b6_dir = Path(args.b1b6_run_dir)
    base_valid = pd.read_csv(b1b6_dir / "results_valid.csv")
    base_test = pd.read_csv(b1b6_dir / "results_test.csv")
    combined_valid = pd.concat([base_valid, new_valid], ignore_index=True)
    combined_test = pd.concat([base_test, new_test], ignore_index=True)
    combined_valid.to_csv(output_dir / "combined_results_valid.csv", index=False)
    combined_test.to_csv(output_dir / "combined_results_test.csv", index=False)
    write_report(output_dir, combined_valid, combined_test, new_valid, new_test)


if __name__ == "__main__":
    main()
