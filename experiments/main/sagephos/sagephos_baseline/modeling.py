from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .embeddings import load_embedding_npz


FEATURE_SETS = {
    "B1_site_only": ("site",),
    "B2_kinase_only": ("kinase",),
    "B3_full_substrate_only": ("substrate",),
    "B4_original_style_mvp": ("kinase", "site"),
    "B5_full_substrate_mvp": ("kinase", "substrate"),
    "B6_combined": ("kinase", "site", "substrate"),
}


def metrics_from_scores(y_true: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    pred = (scores >= threshold).astype(int)
    return {
        "auroc": float(roc_auc_score(y_true, scores)),
        "auprc": float(average_precision_score(y_true, scores)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred)),
        "mcc": float(matthews_corrcoef(y_true, pred)),
    }


def matrix_for_feature_set(
    rows: pd.DataFrame,
    feature_set: str,
    embeddings: dict[str, dict[str, np.ndarray]],
) -> np.ndarray:
    parts = []
    for kind in FEATURE_SETS[feature_set]:
        if kind == "site":
            hashes = rows["site_seq_hash"]
        elif kind == "kinase":
            hashes = rows["kin_seq_hash"]
        elif kind == "substrate":
            hashes = rows["sub_seq_hash"]
        else:
            raise ValueError(kind)
        emb = embeddings[kind]
        missing = sorted(set(hashes.astype(str)) - set(emb))
        if missing:
            raise ValueError(f"{feature_set}/{kind} missing {len(missing)} embeddings, first {missing[:5]}")
        parts.append(np.stack([emb[str(h)] for h in hashes]).astype(np.float32))
    return np.concatenate(parts, axis=1).astype(np.float32)


def configure_cpu_threads(num_cpus: int | None) -> None:
    if num_cpus is None:
        return
    for name in [
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ]:
        os.environ[name] = str(num_cpus)


def fit_logreg(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    n_jobs: int,
) -> np.ndarray:
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            solver="lbfgs",
            class_weight="balanced",
            n_jobs=n_jobs,
            random_state=42,
        ),
    )
    model.fit(X_train, y_train)
    return model.predict_proba(X_eval)[:, 1].astype(np.float32)


def run_autogluon(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_valid: np.ndarray,
    y_valid: np.ndarray,
    X_test: np.ndarray,
    output_dir: Path,
    time_limit: int | None,
    presets: str,
    num_cpus: int | None,
    excluded_model_types: list[str] | None,
) -> tuple[np.ndarray, np.ndarray, str]:
    from autogluon.tabular import TabularDataset, TabularPredictor

    output_dir.mkdir(parents=True, exist_ok=True)
    feature_names = [f"f_{i}" for i in range(X_train.shape[1])]
    train_df = pd.DataFrame(X_train, columns=feature_names)
    train_df["label"] = y_train
    valid_df = pd.DataFrame(X_valid, columns=feature_names)
    valid_df["label"] = y_valid
    test_df = pd.DataFrame(X_test, columns=feature_names)

    predictor = TabularPredictor(
        label="label",
        problem_type="binary",
        eval_metric="roc_auc",
        path=str(output_dir),
        verbosity=2,
    ).fit(
        train_data=TabularDataset(train_df),
        tuning_data=TabularDataset(valid_df),
        presets=presets,
        time_limit=time_limit,
        num_cpus=num_cpus or "auto",
        excluded_model_types=excluded_model_types,
        save_space=True,
    )
    valid_scores = predictor.predict_proba(valid_df.drop(columns=["label"]))[1].to_numpy(dtype=np.float32)
    test_scores = predictor.predict_proba(test_df)[1].to_numpy(dtype=np.float32)
    return valid_scores, test_scores, str(predictor.model_best)


def run_baselines(
    prepared_rows: Path,
    site_npz: Path,
    kinase_npz: Path,
    substrate_npz: Path,
    output_dir: Path,
    classifiers: list[str],
    feature_sets: list[str],
    autogluon_time_limit: int | None,
    autogluon_presets: str,
    num_cpus: int | None,
    logreg_n_jobs: int,
    excluded_model_types: list[str] | None,
) -> None:
    configure_cpu_threads(num_cpus)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = pd.read_parquet(prepared_rows)
    split_rows = {split: rows[rows["split"] == split].reset_index(drop=True) for split in ["train", "valid", "test"]}
    y = {split: split_rows[split]["label"].to_numpy(dtype=np.int64) for split in split_rows}
    embeddings = {
        "site": load_embedding_npz(site_npz),
        "kinase": load_embedding_npz(kinase_npz),
        "substrate": load_embedding_npz(substrate_npz),
    }

    valid_metrics = []
    test_metrics = []
    run_config = {
        "prepared_rows": str(prepared_rows),
        "site_npz": str(site_npz),
        "kinase_npz": str(kinase_npz),
        "substrate_npz": str(substrate_npz),
        "feature_sets": feature_sets,
        "classifiers": classifiers,
        "autogluon_time_limit": autogluon_time_limit,
        "autogluon_presets": autogluon_presets,
        "num_cpus": num_cpus,
        "logreg_n_jobs": logreg_n_jobs,
        "excluded_model_types": excluded_model_types,
    }
    (output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    for feature_set in feature_sets:
        X_train = matrix_for_feature_set(split_rows["train"], feature_set, embeddings)
        X_valid = matrix_for_feature_set(split_rows["valid"], feature_set, embeddings)
        X_test = matrix_for_feature_set(split_rows["test"], feature_set, embeddings)

        for classifier in classifiers:
            if classifier == "logreg":
                valid_scores = fit_logreg(X_train, y["train"], X_valid, logreg_n_jobs)
                test_scores = fit_logreg(
                    np.concatenate([X_train, X_valid], axis=0),
                    np.concatenate([y["train"], y["valid"]], axis=0),
                    X_test,
                    logreg_n_jobs,
                )
                best_model = "LogisticRegression"
            elif classifier == "autogluon":
                valid_scores, test_scores, best_model = run_autogluon(
                    X_train,
                    y["train"],
                    X_valid,
                    y["valid"],
                    X_test,
                    output_dir / "autogluon_models" / feature_set,
                    autogluon_time_limit,
                    autogluon_presets,
                    num_cpus,
                    excluded_model_types,
                )
            else:
                raise ValueError(f"Unknown classifier {classifier}")

            valid_row = {
                "feature_set": feature_set,
                "classifier": classifier,
                "best_model": best_model,
                "split": "valid",
                **metrics_from_scores(y["valid"], valid_scores),
            }
            test_row = {
                "feature_set": feature_set,
                "classifier": classifier,
                "best_model": best_model,
                "split": "test",
                **metrics_from_scores(y["test"], test_scores),
            }
            valid_metrics.append(valid_row)
            test_metrics.append(test_row)

            pred_dir = output_dir / "predictions_test"
            pred_dir.mkdir(exist_ok=True)
            pd.DataFrame(
                {
                    "sample_id": split_rows["test"]["sample_id"],
                    "label": y["test"],
                    "score": test_scores,
                    "prediction": (test_scores >= 0.5).astype(int),
                    "feature_set": feature_set,
                    "classifier": classifier,
                }
            ).to_csv(pred_dir / f"{feature_set}__{classifier}.csv", index=False)

    valid_df = pd.DataFrame(valid_metrics)
    test_df = pd.DataFrame(test_metrics)
    valid_df.to_csv(output_dir / "results_valid.csv", index=False)
    test_df.to_csv(output_dir / "results_test.csv", index=False)
    write_report(valid_df, test_df, output_dir)


def write_report(valid_df: pd.DataFrame, test_df: pd.DataFrame, output_dir: Path) -> None:
    lines = [
        "# SAGEPhos Baseline MVP Results",
        "",
        "## Validation",
        "",
        valid_df.sort_values("auroc", ascending=False).to_markdown(index=False),
        "",
        "## Test",
        "",
        test_df.sort_values("auroc", ascending=False).to_markdown(index=False),
        "",
        "## SAGEPhos Reference",
        "",
        "Add reported warm-start SAGEPhos metrics here after running or extracting the checkpoint evaluation.",
    ]
    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
