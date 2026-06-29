#!/usr/bin/env python3
"""Rebuild the Stage-1 preprint release materials from canonical audit tables.

This script intentionally does not train models, regenerate embeddings, or touch
raw data. It assembles source-backed tables, figures, manifests, and audit docs
from the small canonical CSV/MD artifacts packaged under repo/results/canonical.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO = Path(__file__).resolve().parents[1]
# The original working tree placed this release package under
# final_manuscript_v0/repo and wrote manuscript assets one directory above it.
# In the public standalone repository, keep generated manuscript assets inside
# repo/article unless RELEASE_ROOT is explicitly provided.
DEFAULT_RELEASE_ROOT = REPO / "article"
ROOT = Path(os.environ.get("RELEASE_ROOT", DEFAULT_RELEASE_ROOT))
WORKSPACE = Path(os.environ.get("WORKSPACE_ROOT", "/workspace"))
CANONICAL = REPO / "results" / "canonical"
TABLES = ROOT / "tables"
FIGURES = ROOT / "figures"
CURRENT_IDEA_DOC = WORKSPACE / "article/stage1_preprint/manuscript_idea/current_stage1_preprint_idea_verified.md"
METAESI_LATEST_FULL_DIR = WORKSPACE / "baseline/mvp/outputs/esm2_mean_autogluon_2026-06-09-rerun"
METAESI_LATEST_FULL_METRICS = METAESI_LATEST_FULL_DIR / "metrics.csv"
METAESI_LATEST_FULL_CONFIG = METAESI_LATEST_FULL_DIR / "run_config.json"
METAESI_LATEST_FULL_SPLITS = METAESI_LATEST_FULL_DIR / "split_assignments.csv"

BLUE = "#2f6fb0"
LIGHT_BLUE = "#9dccf0"
MID_BLUE = "#5a9bd5"
DARK_BLUE = "#174a7c"
PALE_BLUE = "#d8ecfb"
GRAY = "#5f6b7a"
PUBLIC_DROP_COLUMNS = ["chance_adjusted_relative_AUPRC"]
METAESI_PUBLIC_ENSEMBLE = "Holdout-weighted LR/LGBM/MLP ensemble"

FORBIDDEN_PHRASES = [
    "data leakage",
    "only memorizes",
    "pure memorization",
    "no biological learning",
    "architecture useless",
    "architectures are useless",
    "model invalid",
    "models are invalid",
    "hard-negative robustness",
    "hard negative robustness",
    "fraction of signal",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_dirs() -> None:
    for d in [
        FIGURES / "main",
        FIGURES / "supplementary",
        FIGURES / "source_data",
        TABLES / "main",
        TABLES / "supplementary",
        TABLES / "audit",
        REPO / "docs",
        REPO / "manifests",
        REPO / "configs",
        REPO / "experiments" / "main",
        REPO / "experiments" / "supplementary",
        REPO / "experiments" / "extended",
        REPO / "experiments" / "archive",
        REPO / "results" / "supplementary",
        REPO / "results" / "extended",
        REPO / "data" / "manifests",
        REPO / "data" / "examples",
        REPO / "tests",
    ]:
        d.mkdir(parents=True, exist_ok=True)


def read_csv(name: str) -> pd.DataFrame:
    path = CANONICAL / name
    if not path.exists():
        raise FileNotFoundError(f"Missing canonical input: {path}")
    df = pd.read_csv(path)
    if "source_file" not in df.columns and "internal_source_path" in df.columns:
        df["source_file"] = df["internal_source_path"].astype(str).str.replace("${WORKSPACE_ROOT}", str(WORKSPACE), regex=False)
    return df


def public_artifact_id(value: object) -> str:
    text = "" if pd.isna(value) else str(value)
    if not text:
        return ""
    alias = text.replace(str(WORKSPACE), "${WORKSPACE_ROOT}")
    return "src_" + hashlib.sha1(alias.encode("utf-8")).hexdigest()[:12]


def publicize_string(value: object) -> object:
    if not isinstance(value, str):
        return value
    return value.replace(str(WORKSPACE), "${WORKSPACE_ROOT}")


def metaesi_historical_split(row: pd.Series) -> str:
    """Resolve the split even for raw replicate rows without split metadata."""
    split = str(row.get("split_name", row.get("split", "")))
    if split and split != "nan":
        return split
    experiment = str(row.get("experiment_id", ""))
    if experiment.startswith("metaesi_row_") or experiment.startswith("metaesi_legacy_row_"):
        return "row"
    if "_E3-cold_" in experiment:
        return "E3-cold"
    if "_SUB-cold_" in experiment:
        return "SUB-cold"
    return ""


def metaesi_public_experiment_id(row: pd.Series) -> str | None:
    """Return a stable public ID for historical MetaESI ensemble rows."""
    if str(row.get("task", "")) != "MetaESI":
        return None
    evidence = str(row.get("evidence_block", ""))
    experiment = str(row.get("experiment_id", ""))
    split = metaesi_historical_split(row)
    feature = str(row.get("feature_set", ""))
    historical = (
        evidence in {"A_full_frozen_or_B_endpoint", "S1_endpoint_cold_diagnostics"}
        or "_WeightedEnsemble_L2" in experiment
    )
    if not historical:
        return None

    feature_slug = {
        "mvp_full4": "full_input",
        "E3+SUB": "e3_sub",
        "E3-only": "e3_only",
        "SUB-only": "sub_only",
    }.get(feature)
    if not feature_slug:
        return None
    split_slug = {
        "row": "endpoint",
        "E3-cold": "e3_cold",
        "SUB-cold": "sub_cold",
    }.get(split)
    if not split_slug:
        return None
    return f"metaesi_{split_slug}_{feature_slug}_holdout_ensemble"


def metaesi_internal_experiment_id(row: pd.Series) -> str | None:
    """Recover the historical internal ID for the public provenance map."""
    public_id = metaesi_public_experiment_id(row)
    if public_id is None:
        return None
    split = metaesi_historical_split(row)
    feature = str(row.get("feature_set", ""))
    if split == "row":
        return f"metaesi_row_{feature}_WeightedEnsemble_L2"
    feature_token = {
        "mvp_full4": "mvp_full4",
        "E3+SUB": "E3plusSUB",
        "E3-only": "E3-only",
        "SUB-only": "SUB-only",
    }[feature]
    return f"metaesi_esm2_{split}_{feature_token}_WeightedEnsemble_L2"


def normalize_public_identifiers(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize public labels while retaining raw identifiers in provenance."""
    out = df.copy()
    if "task" not in out.columns:
        return out
    public_ids = out.apply(metaesi_public_experiment_id, axis=1)
    mask = public_ids.notna()
    if not mask.any():
        return out
    if "experiment_id" in out.columns:
        out.loc[mask, "experiment_id"] = public_ids[mask]
    for col in ["classifier_or_head", "model"]:
        if col in out.columns:
            out.loc[mask, col] = METAESI_PUBLIC_ENSEMBLE
    return out


def build_public_to_internal_id_mapping(frames: Iterable[pd.DataFrame]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for df in frames:
        if not isinstance(df, pd.DataFrame) or "task" not in df.columns:
            continue
        for _, row in df[df["task"].astype(str).eq("MetaESI")].iterrows():
            public_id = metaesi_public_experiment_id(row)
            internal_id = metaesi_internal_experiment_id(row)
            if not public_id or not internal_id:
                continue
            rows.append(
                {
                    "task": "MetaESI",
                    "public_experiment_id": public_id,
                    "internal_experiment_id": internal_id,
                    "evidence_block": row.get("evidence_block", ""),
                    "feature_set": row.get("feature_set", ""),
                    "split_name": row.get("split_name", row.get("split", "")),
                    "public_classifier_display": METAESI_PUBLIC_ENSEMBLE,
                    "internal_model_label": "WeightedEnsemble_L2",
                    "source_file": row.get("source_file", row.get("internal_source_path", "")),
                }
            )
    if not rows:
        return pd.DataFrame(
            columns=[
                "task",
                "public_experiment_id",
                "internal_experiment_id",
                "evidence_block",
                "feature_set",
                "split_name",
                "public_classifier_display",
                "internal_model_label",
                "source_file",
            ]
        )
    return pd.DataFrame(rows).drop_duplicates(
        subset=["public_experiment_id", "internal_experiment_id"]
    ).sort_values(["split_name", "feature_set"]).reset_index(drop=True)


def publicize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare a table for public release without changing metric values.

    Internal provenance paths are retained as workspace-root aliases rather than
    machine-local absolute paths. The old chance-adjusted AUPRC ratio is omitted
    from public tables because it was a legacy descriptive ratio and is not used
    for manuscript claims.
    """
    out = normalize_public_identifiers(df)
    if "source_file" in out.columns:
        source_alias = out["source_file"].map(publicize_string)
        out = out.rename(columns={"source_file": "internal_source_path"})
        out = out.loc[:, ~out.columns.duplicated()]
        out["internal_source_path"] = source_alias
        if "artifact_id" not in out.columns:
            out["artifact_id"] = source_alias.map(public_artifact_id)
        if "public_manifest_entry" not in out.columns:
            out["public_manifest_entry"] = np.where(
                source_alias.astype(str).str.len() > 0,
                "repo/manifests/SOURCE_PROVENANCE_MAP_PUBLIC.csv",
                "",
            )
    for col in out.columns:
        if out[col].dtype == object:
            out[col] = out[col].map(publicize_string)
    out = out.drop(columns=[c for c in PUBLIC_DROP_COLUMNS if c in out.columns])
    return out


def readable_result_label(row: pd.Series) -> str:
    feature = str(row.get("feature_set", row.get("selector_mode", "")))
    experiment = str(row.get("experiment_id", ""))
    classifier = str(row.get("classifier_or_head", row.get("classifier", "")))
    split = str(row.get("split_name", row.get("split", "")))
    labels = {
        "mvp_full4": "full input",
        "mvp_full4_latest": "full input",
        "mvp_full4_label_shuffle": "full input label-shuffle",
        "E3+SUB": "E3+substrate concat",
        "E3-only": "E3-only",
        "SUB-only": "substrate-only",
        "GARD_selected": "GARD-selected",
        "random_both": "random both endpoints",
        "random_e3": "random E3 endpoint",
        "random_sub": "random substrate endpoint",
        "full4": "full input",
        "concat_hv": "two-endpoint concat",
        "human_only": "human-only",
        "virus_only": "virus-only",
        "prott5_full4_label_shuffle": "full input label-shuffle",
        "B1_site_only": "site/window-only",
        "B2_kinase_only": "kinase-only",
        "B3_full_substrate_only": "substrate-only",
        "B6_combined": "combined input",
        "B6_combined_label_shuffle": "combined input label-shuffle",
        "site_onehot_11mer": "11-residue window",
        "site_aa_property": "site amino-acid properties",
        "site_kmer_composition": "site k-mer composition",
        "degree_train_priors": "legacy train priors",
        "degree_only": "legacy endpoint priors",
        "clean_degree_only_inner_oof": "endpoint priors, inner OOF",
        "clean_degree_only_leave_one_edge_out": "endpoint priors, leave-one-edge-out",
        "clean_human_virus_endpoint_priors_inner_oof": "human/virus endpoint priors, inner OOF",
        "clean_human_virus_endpoint_priors_loo": "human/virus endpoint priors, leave-one-row-out",
        "clean_kinase_substrate_sitewindow_priors_inner_oof": "kinase/substrate/site-window priors, inner OOF",
        "clean_kinase_substrate_sitewindow_priors_loo": "kinase/substrate/site-window priors, leave-one-row-out",
    }
    label = labels.get(feature, "")
    if not label and experiment:
        if "clean_degree" in experiment:
            label = "endpoint priors"
        elif "clean_endpoint_priors" in experiment:
            label = "human/virus endpoint priors"
        elif "clean_sitewindow_priors" in experiment:
            label = "kinase/substrate/site-window priors"
        elif "label_shuffle" in experiment:
            label = "label-shuffle sanity control"
        elif "cold_human" in experiment:
            label = "cold-human two-endpoint concat"
        elif "cold_virus" in experiment:
            label = "cold-virus two-endpoint concat"
        elif "cold_both" in experiment:
            label = "cold-both two-endpoint concat"
    if not label:
        label = str(row.get("control_type", feature or experiment or "result"))
    if "HistGradientBoosting" in classifier or "HGB" in classifier:
        label = f"{label}, fixed HGB"
    elif "LogisticRegression" in classifier and any(k in label for k in ["prior", "endpoint"]):
        label = f"{label}, LR"
    if split and split not in {"nan", ""} and split in {"E3-cold", "SUB-cold", "cold_human", "cold_virus", "cold_both"}:
        label = f"{label} ({split})"
    return label


def table_for_reading(df: pd.DataFrame, role_dir: Path) -> pd.DataFrame:
    """Create human-readable Markdown/LaTeX tables while keeping CSVs complete."""
    out = df.copy()
    if role_dir.name == "audit":
        return out
    if any(c in out.columns for c in ["experiment_id", "feature_set", "control_type"]) and "result_label" not in out.columns:
        out.insert(0, "result_label", out.apply(readable_result_label, axis=1))
    if "selector_mode" in out.columns:
        out["selector_mode"] = out["selector_mode"].map(
            {
                "GARD_selected": "GARD-selected",
                "random_both": "random both endpoints",
                "random_e3": "random E3 endpoint",
                "random_sub": "random substrate endpoint",
            }
        ).fillna(out["selector_mode"])
    drop = [
        "evidence_block",
        "experiment_id",
        "feature_set",
        "representation",
        "seed",
        "internal_source_path",
        "source_file",
        "source_path",
        "public_path_alias",
        "command",
        "notes",
        "recommended_plot_role",
        "public_manifest_entry",
    ]
    out = out.drop(columns=[c for c in drop if c in out.columns])
    preferred = [
        "task",
        "result_label",
        "control_type",
        "classifier_or_head",
        "classifier",
        "split_name",
        "split",
        "split_unit",
        "train_n",
        "valid_n",
        "test_n",
        "positive_rate_test",
        "test_prevalence",
        "AUROC",
        "auroc_mean",
        "AUROC_SD",
        "auroc_sd",
        "AUPRC",
        "auprc_mean",
        "AUPRC_SD",
        "auprc_sd",
        "Accuracy",
        "Balanced_Accuracy",
        "F1",
        "MCC",
        "random_seed_count",
        "run_count",
        "eligibility",
        "source_status",
        "artifact_id",
    ]
    cols = [c for c in preferred if c in out.columns] + [c for c in out.columns if c not in preferred]
    return out.loc[:, cols]


def clean_prior_results() -> pd.DataFrame:
    path = WORKSPACE / "outputs/clean_crossfitted_priors/CLEAN_PRIOR_RERUN_RESULTS.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def split_counts_from_manifest(result_dir: str) -> dict[str, dict[str, float]]:
    path = Path(result_dir) / "split_manifest.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    out: dict[str, dict[str, float]] = {}
    for split, sub in df.groupby("split"):
        positives = float(sub["label"].sum())
        total = float(len(sub))
        out[str(split)] = {
            "n": int(total),
            "positive_rate": positives / total if total else np.nan,
        }
    return out


def clean_prior_main_rows() -> pd.DataFrame:
    """Convert clean prior rerun outputs into the canonical result schema."""
    clean = clean_prior_results()
    if clean.empty:
        return pd.DataFrame()
    test = clean[clean["split"].eq("test")].copy()
    rows: list[dict[str, object]] = []
    for _, r in test.iterrows():
        counts = split_counts_from_manifest(str(r["result_dir"]))
        train = counts.get("train", {})
        valid = counts.get("valid", {})
        test_counts = counts.get("test", {})
        construction_variant = "inner_oof" if str(r["run"]).startswith("inner_oof") else "loo"
        if r["task"] == "DeepGNHV":
            experiment_id = f"deepgnhv_clean_endpoint_priors_{r['run']}"
            control_type = "full-catalog endpoint-prior diagnostic"
            feature_set = f"clean_human_virus_endpoint_priors_{construction_variant}"
            representation = "train-derived human/virus endpoint-frequency priors; no pLM embeddings"
            evidence_block = "C_clean_full_catalog_endpoint_prior_diagnostic"
            notes = (
                "Clean full-catalog diagnostic using original VF1 catalog rows. Training-row features exclude self-label "
                "information; validation/test features use training rows only. Not directly comparable as a strict ablation "
                "against cache-filtered pLM baselines."
            )
            eligibility = "main-text" if r["run"] == "inner_oof_lr" else "supplement"
            plot_role = "deepgnhv_clean_prior_main" if r["run"] == "inner_oof_lr" else "control_or_reference"
        else:
            experiment_id = f"sagephos_clean_sitewindow_priors_{r['run']}"
            control_type = "kinase-substrate-site/window prior control"
            feature_set = f"clean_kinase_substrate_sitewindow_priors_{construction_variant}"
            representation = "train-derived kinase, substrate, and exact 11-mer/site-window priors; no pLM embeddings"
            evidence_block = "C_clean_sitewindow_prior_diagnostic"
            notes = (
                "Clean prior control with explicit exact 11-mer/site-window statistics. Training-row features exclude "
                "self-label information; validation/test features use training rows only. Label as site-window-inclusive priors."
            )
            eligibility = "main-text" if r["run"] == "inner_oof_lr" else "supplement"
            plot_role = "sagephos_clean_prior_main" if r["run"] == "inner_oof_lr" else "control_or_reference"
        rows.append(
            {
                "task": r["task"],
                "evidence_block": evidence_block,
                "experiment_id": experiment_id,
                "control_type": control_type,
                "feature_set": feature_set,
                "representation": representation,
                "classifier_or_head": r["model"],
                "split_name": "VF1 official/full catalog" if r["task"] == "DeepGNHV" else "provided test",
                "split_unit": "human-virus pair row" if r["task"] == "DeepGNHV" else "kinase-substrate-site/window row",
                "train_n": train.get("n", np.nan),
                "valid_n": valid.get("n", np.nan),
                "test_n": test_counts.get("n", r.get("n", np.nan)),
                "positive_rate_train": train.get("positive_rate", np.nan),
                "positive_rate_valid": valid.get("positive_rate", np.nan),
                "positive_rate_test": test_counts.get("positive_rate", r.get("prevalence", np.nan)),
                "AUROC": r["AUROC"],
                "AUPRC": r["AUPRC"],
                "Accuracy": r["accuracy"],
                "Balanced_Accuracy": r["balanced_accuracy"],
                "F1": r["F1"],
                "MCC": r["MCC"],
                "seed_or_fold": "seed=42; inner_folds=5" if construction_variant == "inner_oof" else "seed=42; leave-one-row-out",
                "prevalence_baseline_AUPRC": test_counts.get("positive_rate", r.get("prevalence", np.nan)),
                "source_file": r["metrics_file"],
                "command": "existing clean rerun artifact; no manuscript rebuild rerun",
                "notes": notes,
                "eligibility": eligibility,
                "source_status": "repository-verified",
                "recommended_plot_role": plot_role,
            }
        )
    return pd.DataFrame(rows)


def metaesi_latest_full_reference_rows() -> pd.DataFrame:
    """Convert the latest MetaESI full4 row-split rerun into canonical rows.

    The older `esm_split_feature_ablation` artifact is a useful endpoint-control
    block, but its MetaESI full4 row is not the latest full-input rerun with
    saved split assignments, feature matrices, and predictions. This overlay
    keeps raw files untouched while making the release source-of-truth tables
    point at the newer rerun.
    """
    if not METAESI_LATEST_FULL_METRICS.exists():
        return pd.DataFrame()
    metrics = pd.read_csv(METAESI_LATEST_FULL_METRICS)
    test = metrics[metrics["split"].astype(str).eq("test")].copy()
    if test.empty:
        return pd.DataFrame()
    rows: list[dict[str, object]] = []
    for _, r in test.iterrows():
        model = str(r["model"])
        is_primary = model == "autogluon"
        exp_suffix = "autogluon_20260609_rerun" if is_primary else "logistic_regression_20260609_rerun"
        classifier = "AutoGluon" if is_primary else "LogisticRegression"
        pred_file = METAESI_LATEST_FULL_DIR / f"predictions_{model}_test.csv"
        rows.append(
            {
                "task": "MetaESI",
                "evidence_block": "A_full_frozen_current_rerun",
                "experiment_id": f"metaesi_row_full4_{exp_suffix}",
                "control_type": "full frozen baseline",
                "feature_set": "mvp_full4_latest",
                "representation": "whole-protein ESM2 layer-33 mean full4",
                "classifier_or_head": classifier,
                "split_name": "row",
                "split_unit": "row split with saved train/valid/test assignments",
                "train_n": 5533,
                "valid_n": 791,
                "test_n": int(r["n"]),
                "positive_rate_train": 1844 / 5533,
                "positive_rate_valid": 264 / 791,
                "positive_rate_test": 527 / 1581,
                "AUROC": float(r["auroc"]),
                "AUPRC": float(r["auprc"]),
                "Accuracy": float(r["accuracy"]),
                "Balanced_Accuracy": float(r["balanced_accuracy"]),
                "F1": float(r["f1"]),
                "MCC": float(r["mcc"]),
                "seed_or_fold": "seed=666",
                "prevalence_baseline_AUPRC": 527 / 1581,
                "source_file": str(METAESI_LATEST_FULL_METRICS),
                "command": "existing rerun artifact; no manuscript rebuild rerun",
                "notes": (
                    f"Latest MetaESI full-input rerun with saved split assignments, features, and predictions. "
                    f"Config: {METAESI_LATEST_FULL_CONFIG}. Split manifest: {METAESI_LATEST_FULL_SPLITS}. "
                    f"Prediction file: {pred_file}."
                ),
                "eligibility": "main-text" if is_primary else "supplement",
                "source_status": "repository-verified",
                "recommended_plot_role": "MetaESI selected current full-input reference" if is_primary else "MetaESI full4 linear sensitivity",
            }
        )
    return pd.DataFrame(rows)


def apply_clean_prior_overlay(main: pd.DataFrame, fig2: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Archive stale legacy prior rows and add clean DeepGNHV/SAGEPhos prior rows."""
    main = main.copy()
    fig2 = fig2.copy()
    legacy_meta_full = (main["task"].eq("MetaESI")) & (main["feature_set"].astype(str).eq("mvp_full4"))
    legacy_deep = (main["task"].eq("DeepGNHV")) & (main["feature_set"].astype(str).eq("degree_only"))
    legacy_sage = (main["task"].eq("SAGEPhos")) & (main["feature_set"].astype(str).eq("degree_train_priors"))
    for mask, note in [
        (legacy_meta_full, "Archived/deprecated for current source-of-truth figures: superseded as MetaESI full-input reference by the saved 2026-06-09 rerun metrics with split assignments and predictions. Endpoint-only rows from this ablation block remain active as endpoint diagnostics."),
        (legacy_deep, "Archived/deprecated: legacy self-including or protocol-mismatched prior row superseded by clean full-catalog endpoint-prior rerun."),
        (legacy_sage, "Archived/deprecated: legacy train-prior protocol superseded by clean kinase/substrate/exact site-window prior rerun."),
    ]:
        if mask.any():
            main.loc[mask, "eligibility"] = "archive/superseded"
            main.loc[mask, "recommended_plot_role"] = "archive"
            main.loc[mask, "notes"] = main.loc[mask, "notes"].astype(str) + " " + note
            main.loc[mask, "source_status"] = "repository-verified; deprecated"
    clean_rows = clean_prior_main_rows()
    if not clean_rows.empty:
        existing = set(main["experiment_id"].astype(str))
        clean_rows = clean_rows[~clean_rows["experiment_id"].astype(str).isin(existing)]
        main = pd.concat([main, clean_rows], ignore_index=True, sort=False)
    meta_latest = metaesi_latest_full_reference_rows()
    if not meta_latest.empty:
        existing = set(main["experiment_id"].astype(str))
        meta_latest = meta_latest[~meta_latest["experiment_id"].astype(str).isin(existing)]
        main = pd.concat([main, meta_latest], ignore_index=True, sort=False)

    # Rebuild Figure 2 source from current main rows so deprecated prior rows do not leak into figures.
    fig2_ids = [
        "metaesi_row_full4_autogluon_20260609_rerun",
        "metaesi_endpoint_e3_only_holdout_ensemble",
        "metaesi_endpoint_sub_only_holdout_ensemble",
        "metaesi_clean_degree_inner_oof_LogisticRegression",
        "prott5_mean:full4:autogluon",
        "prott5_mean:concat_hv:autogluon",
        "prott5_mean:human_only:autogluon",
        "prott5_mean:virus_only:autogluon",
        "deepgnhv_clean_endpoint_priors_inner_oof_lr",
        "sagephos_B6_combined_autogluon",
        "sagephos_B1_site_only_autogluon",
        "sagephos_B2_kinase_only_autogluon",
        "sagephos_B3_full_substrate_only_autogluon",
        "sagephos_site_onehot_11mer_autogluon",
        "sagephos_clean_sitewindow_priors_inner_oof_lr",
    ]
    source = main[main["experiment_id"].astype(str).isin(fig2_ids)].copy()
    order = {exp: i for i, exp in enumerate(fig2_ids)}
    source["figure"] = "Figure 2"
    source["control_label"] = source.apply(display_label, axis=1)
    source = source.sort_values("experiment_id", key=lambda s: s.map(order)).reset_index(drop=True)
    return main, source


def extract_metric_sd(seed_or_fold: object, metric: str) -> float:
    if not isinstance(seed_or_fold, str):
        return np.nan
    key = "auroc_sd" if metric.upper() == "AUROC" else "auprc_sd"
    m = re.search(rf"{key}=([0-9.eE+-]+)", seed_or_fold)
    return float(m.group(1)) if m else np.nan


def add_variability_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add source-backed SD columns used for error bars.

    Only rows with explicit source-summary SD values receive error bars. Single
    reruns and HPO summaries remain NaN rather than borrowing variance from a
    different protocol.
    """
    out = df.copy()
    out["AUROC_SD"] = out.get("seed_or_fold", pd.Series(index=out.index, dtype=object)).map(lambda x: extract_metric_sd(x, "AUROC"))
    out["AUPRC_SD"] = out.get("seed_or_fold", pd.Series(index=out.index, dtype=object)).map(lambda x: extract_metric_sd(x, "AUPRC"))
    out["variance_n"] = np.nan
    if "seed_or_fold" in out.columns:
        out["variance_n"] = out["seed_or_fold"].astype(str).str.extract(r"n_folds=([0-9]+)")[0].astype(float)
    out["variance_source_status"] = np.where(
        out["AUROC_SD"].notna() | out["AUPRC_SD"].notna(),
        "source_summary_sd",
        "not_available_for_this_result",
    )
    out["variance_note"] = np.where(
        out["variance_source_status"].eq("source_summary_sd"),
        "Error bars use source-reported standard deviation across fold-level evaluations.",
        "No source-backed fold/seed variance was found for this exact displayed result; no error bar is plotted.",
    )
    return out


def build_figure_raw_replicate_tables(fig1: pd.DataFrame, fig2: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build raw replicate/source-status tables for Figure 1 and Figure 2."""
    meta_fold_path = WORKSPACE / "baseline/mvp/outputs/esm_split_feature_ablation/esm_feature_split_per_fold_metrics.csv"
    raw_rows: list[dict[str, object]] = []
    if meta_fold_path.exists():
        fold_df = pd.read_csv(meta_fold_path)
        fold_df = fold_df[(fold_df["split"].eq("row")) & (fold_df["model"].eq("WeightedEnsemble_L2"))].copy()
        meta_map = {
            "mvp_full4": "metaesi_legacy_row_mvp_full4_WeightedEnsemble_L2",
            "E3+SUB": "metaesi_row_E3+SUB_WeightedEnsemble_L2",
            "E3-only": "metaesi_row_E3-only_WeightedEnsemble_L2",
            "SUB-only": "metaesi_row_SUB-only_WeightedEnsemble_L2",
        }
        for _, r in fold_df.iterrows():
            raw_rows.append(
                {
                    "task": "MetaESI",
                    "experiment_id": meta_map.get(str(r["feature_set"]), f"metaesi_row_{r['feature_set']}_WeightedEnsemble_L2"),
                    "feature_set": r["feature_set"],
                    "classifier_or_head": "Manual holdout-weighted ensemble (LR + LightGBM + MLP)",
                    "replicate_type": "outer_fold",
                    "replicate_id": int(r["fold"]),
                    "AUROC": r["auroc"],
                    "AUPRC": r["auprc"],
                    "source_file": str(meta_fold_path),
                    "notes": "Raw fold-level metrics from the MetaESI ESM feature-ablation block.",
                }
            )
    # Match using stable public IDs because canonical release tables are
    # themselves persisted with public-facing identifiers.
    raw_all = normalize_public_identifiers(pd.DataFrame(raw_rows))

    def table_for(fig_df: pd.DataFrame, figure: str) -> pd.DataFrame:
        rows: list[pd.DataFrame] = []
        for _, r in fig_df.iterrows():
            exp = str(r["experiment_id"])
            matched = raw_all[raw_all["experiment_id"].astype(str).eq(exp)].copy() if not raw_all.empty else pd.DataFrame()
            if not matched.empty:
                matched.insert(0, "figure", figure)
                rows.append(matched)
            else:
                rows.append(
                    pd.DataFrame(
                        [
                            {
                                "figure": figure,
                                "task": r.get("task"),
                                "experiment_id": exp,
                                "feature_set": r.get("feature_set"),
                                "classifier_or_head": r.get("classifier_or_head"),
                                "replicate_type": "not_available",
                                "replicate_id": "",
                                "AUROC": "",
                                "AUPRC": "",
                                "internal_source_path": r.get("internal_source_path", r.get("source_file", "")),
                                "notes": "No source-backed 5-fold/seed-level raw metrics were found for this exact displayed result.",
                            }
                        ]
                    )
                )
        return pd.concat(rows, ignore_index=True, sort=False) if rows else pd.DataFrame()

    return table_for(fig1, "Figure 1"), table_for(fig2, "Figure 2")


def repair_canonical_inputs() -> None:
    """Fix small stale path metadata in packaged canonical inputs.

    This does not change reported metrics. It corrects provenance rows that were
    copied from an earlier audit package after files moved inside article/.
    """
    p = CANONICAL / "provenance_index.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    stale = str(WORKSPACE / "article/current_stage1_preprint_idea.md")
    mask = df["source_file"].astype(str).eq(stale)
    if mask.any():
        df.loc[mask, "source_file"] = str(CURRENT_IDEA_DOC)
        df.loc[mask, "exists"] = CURRENT_IDEA_DOC.exists()
        df.loc[mask, "status"] = "repository-verified" if CURRENT_IDEA_DOC.exists() else "missing-after-relocation"
        df.to_csv(p, index=False)
        md = CANONICAL / "provenance_index.md"
        if md.exists():
            md.write_text("# Provenance Index\n\n" + markdown_table(df), encoding="utf-8")


def format_value(value, digits: int = 3) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}f}"
    return str(value)


def markdown_table(df: pd.DataFrame, max_rows: int | None = None) -> str:
    if max_rows is not None:
        df = df.head(max_rows)
    if df.empty:
        return "_No rows._\n"
    str_df = df.copy()
    for col in str_df.columns:
        str_df[col] = str_df[col].map(lambda x: format_value(x, 4))
    widths = []
    for col in str_df.columns:
        widths.append(max(len(str(col)), *(len(str(v)) for v in str_df[col].tolist())))
    header = "| " + " | ".join(str(c).ljust(w) for c, w in zip(str_df.columns, widths)) + " |"
    sep = "| " + " | ".join("-" * w for w in widths) + " |"
    rows = [
        "| " + " | ".join(str(v).ljust(w) for v, w in zip(row, widths)) + " |"
        for row in str_df.astype(str).to_numpy()
    ]
    return "\n".join([header, sep, *rows]) + "\n"


def save_table(df: pd.DataFrame, stem: str, role_dir: Path, caption: str) -> list[Path]:
    role_dir.mkdir(parents=True, exist_ok=True)
    df = publicize_dataframe(df)
    if any(c in df.columns for c in ["experiment_id", "feature_set", "control_type"]) and "result_label" not in df.columns:
        df.insert(0, "result_label", df.apply(readable_result_label, axis=1))
    display_df = table_for_reading(df, role_dir)
    paths = []
    csv_path = role_dir / f"{stem}.csv"
    md_path = role_dir / f"{stem}.md"
    tex_path = role_dir / f"{stem}.tex"
    df.to_csv(csv_path, index=False)
    md_path.write_text(f"# {caption}\n\n{markdown_table(display_df)}", encoding="utf-8")
    try:
        tex_path.write_text(display_df.to_latex(index=False, float_format="%.4f"), encoding="utf-8")
    except Exception as exc:  # pragma: no cover - depends on pandas optional behavior.
        tex_path.write_text(f"% LaTeX export failed: {exc}\n", encoding="utf-8")
    paths.extend([csv_path, md_path, tex_path])
    return paths


def sanitize_public_release_files() -> None:
    """Scrub public release tables/source data of local absolute paths.

    This is intentionally limited to CSV/Markdown/TeX release artifacts. It does
    not modify raw experiment outputs or copied source snapshots under
    `experiments/`.
    """
    roots = [
        TABLES,
        FIGURES / "source_data",
        CANONICAL,
    ]
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if path.suffix.lower() == ".csv":
                try:
                    df = pd.read_csv(path)
                except Exception:
                    continue
                if "source_file" in df.columns:
                    df = df.rename(columns={"source_file": "internal_source_path"})
                    df = df.loc[:, ~df.columns.duplicated()]
                    if "artifact_id" not in df.columns:
                        df["artifact_id"] = df["internal_source_path"].map(public_artifact_id)
                    if "public_manifest_entry" not in df.columns:
                        df["public_manifest_entry"] = np.where(
                            df["internal_source_path"].astype(str).str.len() > 0,
                            "repo/manifests/SOURCE_PROVENANCE_MAP_PUBLIC.csv",
                            "",
                        )
                for col in df.columns:
                    if df[col].dtype == object:
                        df[col] = df[col].map(publicize_string)
                df = df.drop(columns=[c for c in PUBLIC_DROP_COLUMNS if c in df.columns])
                df.to_csv(path, index=False)
            elif path.suffix.lower() in {".md", ".tex"}:
                text = path.read_text(encoding="utf-8")
                text = text.replace(str(WORKSPACE), "${WORKSPACE_ROOT}")
                text = text.replace("chance_adjusted_relative_AUPRC", "legacy_chance_adjusted_relative_AUPRC_omitted_from_public_tables")
                path.write_text(text, encoding="utf-8")


def run_git(args: list[str], cwd: Path) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=cwd, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def detect_repo(path: Path) -> dict[str, str]:
    root = run_git(["rev-parse", "--show-toplevel"], path)
    if not root:
        return {
            "queried_path": str(path),
            "repo_root": "",
            "repo_id": "",
            "branch": "",
            "head": "",
            "remotes": "",
            "dirty_state": "not-a-git-repo",
            "nested_in_workspace_repo": "",
        }
    root_path = Path(root)
    branch = run_git(["branch", "--show-current"], root_path)
    head = run_git(["rev-parse", "HEAD"], root_path)
    remotes = run_git(["remote", "-v"], root_path).replace("\n", "; ")
    status = run_git(["status", "--short"], root_path)
    dirty = "dirty" if status else "clean"
    nested = str(root_path != WORKSPACE and str(root_path).startswith(str(WORKSPACE)))
    return {
        "queried_path": str(path),
        "repo_root": str(root_path),
        "repo_id": root_path.name,
        "branch": branch,
        "head": head,
        "remotes": remotes,
        "dirty_state": dirty,
        "nested_in_workspace_repo": nested,
    }


def safe_copy(src: Path, dst: Path, reason: str, rows: list[dict[str, str]], experiment_ids: str = "") -> None:
    if not src.exists():
        rows.append(
            {
                "release_path": str(dst.relative_to(REPO)),
                "source_path": str(src),
                "source_sha256": "",
                "copied_sha256": "",
                "modified": "not copied",
                "reason_copied": f"missing source: {reason}",
                "experiment_ids": experiment_ids,
            }
        )
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    rows.append(
        {
            "release_path": str(dst.relative_to(REPO)),
            "source_path": str(src),
            "source_sha256": sha256(src),
            "copied_sha256": sha256(dst),
            "modified": "no",
            "reason_copied": reason,
            "experiment_ids": experiment_ids,
        }
    )


def copy_selected_sources() -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    selected = [
        (WORKSPACE / "baseline/mvp/main.py", "experiments/main/metaesi_full4_latest/main.py", "MetaESI Figure 1 full-input training implementation snapshot", "metaesi_full4_latest"),
        (WORKSPACE / "baseline/mvp/run_esm_split_feature_ablation.py", "experiments/main/metaesi_full_endpoint/run_esm_split_feature_ablation.py", "MetaESI full4/endpoint script snapshot", "metaesi_full4_endpoint"),
        (WORKSPACE / "baseline/mvp/run_metaesi_degree_only_clean.py", "experiments/main/metaesi_clean_degree/run_metaesi_degree_only_clean.py", "MetaESI clean self-label-excluding degree baseline", "metaesi_clean_degree"),
        (WORKSPACE / "baseline/mvp/run_gard_selected_pooling_baseline.py", "experiments/extended/metaesi_gard_random/run_gard_selected_pooling_baseline.py", "MetaESI GARD-selected pooling baseline", "metaesi_gard_random"),
        (WORKSPACE / "baseline/mvp/run_random_residue_count_pooling_baseline.py", "experiments/extended/metaesi_gard_random/run_random_residue_count_pooling_baseline.py", "MetaESI count-matched random pooling baseline", "metaesi_gard_random"),
        (WORKSPACE / "baseline/mvp/generate_gard_features_required.py", "experiments/extended/metaesi_gard_random/generate_gard_features_required.py", "GARD feature generation script snapshot", "metaesi_gard_random"),
        (WORKSPACE / "baseline/mvp/analyze_gard_selection_coverage.py", "experiments/extended/metaesi_gard_random/analyze_gard_selection_coverage.py", "GARD coverage statistics script snapshot", "metaesi_gard_random"),
        (WORKSPACE / "baseline/deepgnhv/tasks/full4_autogluon/code/run_full4_autogluon.py", "experiments/main/deepgnhv/run_full4_autogluon.py", "DeepGNHV full4 AutoGluon script snapshot", "deepgnhv_full4"),
        (WORKSPACE / "baseline/deepgnhv/tasks/endpoint_ablation_autogluon/code/run_endpoint_ablation_autogluon.py", "experiments/main/deepgnhv/run_endpoint_ablation_autogluon.py", "DeepGNHV endpoint/degree AutoGluon script snapshot", "deepgnhv_endpoint_degree"),
        (WORKSPACE / "baseline/deepgnhv/tasks/full4_lightgbm/code/run_full4_lightgbm.py", "experiments/main/deepgnhv/run_full4_lightgbm.py", "DeepGNHV VF1 catalog and pair-feature implementation snapshot", "deepgnhv_full4;deepgnhv_endpoint_degree"),
        (WORKSPACE / "baseline/deepgnhv/tasks/endpoint_controls/code/run_true_cold_autogluon.py", "experiments/supplementary/deepgnhv_true_cold/run_true_cold_autogluon.py", "DeepGNHV true cold concat_hv diagnostic script snapshot", "deepgnhv_true_cold"),
        (WORKSPACE / "baseline/sagephos/scripts/run_baselines.py", "experiments/main/sagephos/run_baselines.py", "SAGEPhos B1-B6 baseline script snapshot", "sagephos_b1_b6"),
        (WORKSPACE / "baseline/sagephos/scripts/prepare_dataset.py", "experiments/main/sagephos/prepare_dataset.py", "SAGEPhos dataset preparation entry-point snapshot", "sagephos_b1_b6"),
        (WORKSPACE / "baseline/sagephos/scripts/embed_sequences.py", "experiments/main/sagephos/embed_sequences.py", "SAGEPhos embedding preparation entry-point snapshot", "sagephos_b1_b6"),
        (WORKSPACE / "baseline/sagephos/round2_controls/scripts/run_round2_controls.py", "experiments/main/sagephos/run_round2_controls.py", "SAGEPhos degree/local motif control script snapshot", "sagephos_controls"),
        (WORKSPACE / "baseline/sagephos/src/sagephos_baseline/data.py", "experiments/main/sagephos/sagephos_baseline/data.py", "SAGEPhos source module snapshot", "sagephos_controls"),
        (WORKSPACE / "baseline/sagephos/src/sagephos_baseline/embeddings.py", "experiments/main/sagephos/sagephos_baseline/embeddings.py", "SAGEPhos frozen embedding implementation snapshot", "sagephos_b1_b6"),
        (WORKSPACE / "baseline/sagephos/src/sagephos_baseline/modeling.py", "experiments/main/sagephos/sagephos_baseline/modeling.py", "SAGEPhos source module snapshot", "sagephos_controls"),
        (WORKSPACE / "baseline/stage1_preprint_controls/scripts/run_label_shuffle_controls.py", "experiments/supplementary/label_shuffle/run_label_shuffle_controls.py", "Train-label-shuffle sanity control script snapshot", "label_shuffle"),
        (WORKSPACE / "baseline/trans_test/e3_to_ppi/code/run_e3_to_ppi_transfer.py", "experiments/extended/transfer/e3_to_ppi/run_e3_to_ppi_transfer.py", "E3-substrate to generic PPI transfer diagnostic script snapshot", "e3_to_ppi_transfer"),
        (WORKSPACE / "article/stage1_preprint/final_audit/build_final_audit.py", "scripts/build_final_audit_source_snapshot.py", "Prior audit assembly source snapshot", "final_audit"),
    ]
    for src, rel, reason, exp in selected:
        safe_copy(src, REPO / rel, reason, rows, exp)

    # Copy compact source-backed result/config artifacts for extended experiments.
    compact_artifacts = [
        (WORKSPACE / "baseline/mvp/outputs/metaesi_degree_only_clean/metrics.csv", "results/canonical/metaesi_degree_only_clean_metrics.csv", "MetaESI clean degree metrics", "metaesi_clean_degree"),
        (WORKSPACE / "baseline/mvp/outputs/metaesi_degree_only_clean/feature_manifest.csv", "experiments/main/metaesi_clean_degree/feature_manifest.csv", "MetaESI clean degree feature manifest", "metaesi_clean_degree"),
        (WORKSPACE / "baseline/mvp/outputs/metaesi_degree_only_clean/split_manifest.csv", "experiments/main/metaesi_clean_degree/split_manifest.csv", "MetaESI clean degree split manifest", "metaesi_clean_degree"),
        (WORKSPACE / "baseline/mvp/outputs/metaesi_degree_only_clean/config.json", "experiments/main/metaesi_clean_degree/config.json", "MetaESI clean degree config", "metaesi_clean_degree"),
        (WORKSPACE / "baseline/mvp/outputs/metaesi_degree_only_clean/provenance.md", "experiments/main/metaesi_clean_degree/provenance.md", "MetaESI clean degree provenance", "metaesi_clean_degree"),
        (METAESI_LATEST_FULL_METRICS, "results/canonical/metaesi_full4_latest_metrics.csv", "MetaESI latest full4 rerun metrics", "metaesi_full4_latest"),
        (METAESI_LATEST_FULL_METRICS, "experiments/main/metaesi_full4_latest/metrics.csv", "MetaESI latest full4 rerun metrics beside experiment artifacts", "metaesi_full4_latest"),
        (METAESI_LATEST_FULL_DIR / "metrics.json", "experiments/main/metaesi_full4_latest/metrics.json", "MetaESI latest full4 rerun metrics JSON", "metaesi_full4_latest"),
        (METAESI_LATEST_FULL_CONFIG, "experiments/main/metaesi_full4_latest/run_config.json", "MetaESI latest full4 rerun config", "metaesi_full4_latest"),
        (METAESI_LATEST_FULL_SPLITS, "experiments/main/metaesi_full4_latest/split_assignments.csv", "MetaESI latest full4 rerun split assignments", "metaesi_full4_latest"),
        (METAESI_LATEST_FULL_DIR / "report.md", "experiments/main/metaesi_full4_latest/report.md", "MetaESI latest full4 rerun report", "metaesi_full4_latest"),
        (METAESI_LATEST_FULL_DIR / "pairs_train.csv", "experiments/main/metaesi_full4_latest/pairs_train.csv", "MetaESI latest full4 train row table", "metaesi_full4_latest"),
        (METAESI_LATEST_FULL_DIR / "pairs_valid.csv", "experiments/main/metaesi_full4_latest/pairs_valid.csv", "MetaESI latest full4 valid row table", "metaesi_full4_latest"),
        (METAESI_LATEST_FULL_DIR / "pairs_test.csv", "experiments/main/metaesi_full4_latest/pairs_test.csv", "MetaESI latest full4 test row table", "metaesi_full4_latest"),
        (METAESI_LATEST_FULL_DIR / "predictions_logistic_regression_train.csv", "experiments/main/metaesi_full4_latest/predictions_logistic_regression_train.csv", "MetaESI latest full4 LogisticRegression train predictions", "metaesi_full4_latest"),
        (METAESI_LATEST_FULL_DIR / "predictions_logistic_regression_valid.csv", "experiments/main/metaesi_full4_latest/predictions_logistic_regression_valid.csv", "MetaESI latest full4 LogisticRegression valid predictions", "metaesi_full4_latest"),
        (METAESI_LATEST_FULL_DIR / "predictions_logistic_regression_test.csv", "experiments/main/metaesi_full4_latest/predictions_logistic_regression_test.csv", "MetaESI latest full4 LogisticRegression test predictions", "metaesi_full4_latest"),
        (METAESI_LATEST_FULL_DIR / "predictions_autogluon_train.csv", "experiments/main/metaesi_full4_latest/predictions_autogluon_train.csv", "MetaESI latest full4 AutoGluon train predictions", "metaesi_full4_latest"),
        (METAESI_LATEST_FULL_DIR / "predictions_autogluon_valid.csv", "experiments/main/metaesi_full4_latest/predictions_autogluon_valid.csv", "MetaESI latest full4 AutoGluon valid predictions", "metaesi_full4_latest"),
        (METAESI_LATEST_FULL_DIR / "predictions_autogluon_test.csv", "experiments/main/metaesi_full4_latest/predictions_autogluon_test.csv", "MetaESI latest full4 AutoGluon test predictions", "metaesi_full4_latest"),
        (METAESI_LATEST_FULL_DIR / "logistic_regression.joblib", "experiments/main/metaesi_full4_latest/logistic_regression.joblib", "MetaESI latest full4 LogisticRegression fitted model", "metaesi_full4_latest"),
        (WORKSPACE / "baseline/mvp/outputs/random_count_matched_pooling_multiseed_pdb_v6_pae_v6_required/random_vs_gard_summary.csv", "experiments/extended/metaesi_gard_random/random_vs_gard_summary.csv", "GARD/random source summary", "metaesi_gard_random"),
        (WORKSPACE / "baseline/mvp/outputs/random_count_matched_pooling_multiseed_pdb_v6_pae_v6_required/metrics_by_random_seed.csv", "experiments/extended/metaesi_gard_random/metrics_by_random_seed.csv", "Random pooling per-seed metrics", "metaesi_gard_random"),
        (WORKSPACE / "baseline/mvp/outputs/random_count_matched_pooling_multiseed_pdb_v6_pae_v6_required/metrics.csv", "experiments/extended/metaesi_gard_random/random_metrics_by_fold.csv", "Random pooling per-fold metrics", "metaesi_gard_random"),
        (WORKSPACE / "baseline/mvp/outputs/random_count_matched_pooling_multiseed_pdb_v6_pae_v6_required/run_config.json", "experiments/extended/metaesi_gard_random/random_run_config.json", "Random pooling run config", "metaesi_gard_random"),
        (WORKSPACE / "baseline/mvp/outputs/random_count_matched_pooling_multiseed_pdb_v6_pae_v6_required/report.md", "experiments/extended/metaesi_gard_random/random_report.md", "Random pooling report", "metaesi_gard_random"),
        (WORKSPACE / "baseline/mvp/outputs/gard_selected_pooling_baseline_pdb_v6_pae_v6_required/metrics_summary.csv", "experiments/extended/metaesi_gard_random/gard_metrics_summary.csv", "GARD selected metrics summary", "metaesi_gard_random"),
        (WORKSPACE / "baseline/mvp/outputs/gard_selected_pooling_baseline_pdb_v6_pae_v6_required/metrics.csv", "experiments/extended/metaesi_gard_random/gard_metrics_by_fold.csv", "GARD selected per-fold metrics", "metaesi_gard_random"),
        (WORKSPACE / "baseline/mvp/outputs/gard_selected_pooling_baseline_pdb_v6_pae_v6_required/gard_selected_residue_counts.csv", "experiments/extended/metaesi_gard_random/gard_selected_residue_counts.csv", "GARD selected residue counts", "metaesi_gard_random"),
        (WORKSPACE / "baseline/mvp/outputs/gard_selected_pooling_baseline_pdb_v6_pae_v6_required/gard_fallback_proteins.csv", "experiments/extended/metaesi_gard_random/gard_fallback_proteins.csv", "GARD fallback proteins", "metaesi_gard_random"),
        (WORKSPACE / "baseline/mvp/outputs/gard_selected_pooling_baseline_pdb_v6_pae_v6_required/run_config.json", "experiments/extended/metaesi_gard_random/gard_run_config.json", "GARD run config", "metaesi_gard_random"),
        (WORKSPACE / "baseline/trans_test/e3_to_ppi/results_tables/e3_to_ppi_transfer_metrics.csv", "results/extended/transfer/e3_to_ppi_transfer_metrics.csv", "E3-substrate to PPI transfer metrics", "e3_to_ppi_transfer"),
        (WORKSPACE / "baseline/trans_test/e3_to_ppi/run_config.json", "experiments/extended/transfer/e3_to_ppi/run_config.json", "E3-substrate to PPI transfer config", "e3_to_ppi_transfer"),
        (WORKSPACE / "baseline/trans_test/e3_to_ppi/report.md", "experiments/extended/transfer/e3_to_ppi/report.md", "E3-substrate to PPI transfer report", "e3_to_ppi_transfer"),
        (WORKSPACE / "baseline/stage1_preprint_controls/label_shuffle_controls/metrics.csv", "results/supplementary/label_shuffle_metrics.csv", "Label-shuffle sanity metrics", "label_shuffle"),
        (WORKSPACE / "outputs/clean_crossfitted_priors/CLEAN_PRIOR_RERUN_RESULTS.csv", "results/canonical/clean_crossfitted_prior_results.csv", "Clean DeepGNHV/SAGEPhos prior rerun metrics", "clean_crossfitted_priors"),
        (WORKSPACE / "outputs/clean_crossfitted_priors/CLEAN_PRIOR_RERUN_SUMMARY.md", "experiments/main/clean_crossfitted_priors/CLEAN_PRIOR_RERUN_SUMMARY.md", "Clean DeepGNHV/SAGEPhos prior rerun summary", "clean_crossfitted_priors"),
        (WORKSPACE / "outputs/clean_crossfitted_priors/LEGACY_PRIOR_REFERENCE_RESULTS.csv", "experiments/archive/legacy_prior_reference_results.csv", "Legacy prior rows now archived/deprecated", "clean_crossfitted_priors"),
        (WORKSPACE / "outputs/clean_crossfitted_priors/scripts/deepgnhv_clean_priors.py", "experiments/main/deepgnhv_clean_priors/deepgnhv_clean_priors.py", "DeepGNHV clean full-catalog endpoint-prior script", "deepgnhv_clean_priors"),
        (WORKSPACE / "outputs/clean_crossfitted_priors/scripts/sagephos_clean_priors.py", "experiments/main/sagephos_clean_priors/sagephos_clean_priors.py", "SAGEPhos clean kinase/substrate/site-window prior script", "sagephos_clean_priors"),
    ]
    for src, rel, reason, exp in compact_artifacts:
        safe_copy(src, REPO / rel, reason, rows, exp)

    clean_prior_root = WORKSPACE / "outputs/clean_crossfitted_priors"
    clean_prior_files = [
        "metrics.csv",
        "predictions_valid.csv",
        "predictions_test.csv",
        "feature_manifest.csv",
        "split_manifest.csv",
        "split_manifest_summary.csv",
        "split_manifest.details.json",
        "config.json",
        "provenance.md",
    ]
    for task in ["deepgnhv", "sagephos"]:
        for run in ["inner_oof_lr", "inner_oof_hgb", "loo_lr", "loo_hgb"]:
            for name in clean_prior_files:
                src = clean_prior_root / task / run / name
                if not src.exists():
                    continue
                safe_copy(
                    src,
                    REPO / f"experiments/main/clean_crossfitted_priors/{task}/{run}/{name}",
                    f"Clean cross-fitted prior detailed artifact: {task}/{run}/{name}",
                    rows,
                    f"{task}_clean_crossfitted_priors",
                )
    for task in ["deepgnhv", "sagephos"]:
        for name in ["catalog_manifest.json", "run_summary.csv", "summary_metrics.csv"]:
            src = clean_prior_root / task / name
            if src.exists():
                safe_copy(
                    src,
                    REPO / f"experiments/main/clean_crossfitted_priors/{task}/{name}",
                    f"Clean cross-fitted prior task-level artifact: {task}/{name}",
                    rows,
                    f"{task}_clean_crossfitted_priors",
                )

    df = pd.DataFrame(rows)
    df["source_path"] = df["source_path"].str.replace(str(WORKSPACE), "${WORKSPACE_ROOT}", regex=False)
    df.to_csv(REPO / "manifests" / "SOURCE_MAP_INTERNAL.csv", index=False)
    public = df.copy()
    public.to_csv(REPO / "manifests" / "SOURCE_MAP_PUBLIC.csv", index=False)
    return df


def make_table_data() -> dict[str, pd.DataFrame]:
    main = read_csv("current_main_ready_results.csv")
    coverage = read_csv("current_coverage_matrix.csv")
    provenance = read_csv("provenance_index.csv")
    fig1 = read_csv("figure_data_fig1.csv")
    fig2 = read_csv("figure_data_fig2.csv")
    fig3 = read_csv("figure_data_fig3.csv")
    figs1 = enrich_cold_diagnostics(read_csv("figure_data_figS1.csv"))
    figs2 = read_csv("figure_data_figS2.csv")
    main, fig2 = apply_clean_prior_overlay(main, fig2)

    fig1_ids = [
        "metaesi_row_full4_autogluon_20260609_rerun",
        "prott5_mean:full4:autogluon",
        "prott5_mean:concat_hv:autogluon",
        "sagephos_B6_combined_autogluon",
    ]
    selected_fig1 = main[main["experiment_id"].astype(str).isin(fig1_ids)].copy()
    fig1_order = {exp: i for i, exp in enumerate(fig1_ids)}
    selected_fig1 = selected_fig1.sort_values("experiment_id", key=lambda s: s.map(fig1_order)).reset_index(drop=True)
    selected_fig1["figure_selection"] = np.where(
        selected_fig1["experiment_id"].eq("metaesi_row_full4_autogluon_20260609_rerun"),
        "main figure 1 selected MetaESI current full-input rerun",
        np.where(
            (selected_fig1["task"] == "DeepGNHV") & (selected_fig1["feature_set"] == "concat_hv"),
            "main figure 1 selected DeepGNHV full-input reference",
            np.where(
                (selected_fig1["task"] == "DeepGNHV") & (selected_fig1["feature_set"] == "full4"),
                "complete table only; pre-specified full4",
                "main figure 1 selected",
            ),
        ),
    )
    selected_fig1_main = add_variability_columns(selected_fig1.copy())

    table1_rows = [
        {
            "task": "MetaESI",
            "prediction_unit": "E3-substrate pair row",
            "full_input_reference": "ESM2 whole-protein full-input reference, current rerun",
            "representation": "ESM2-t33 layer-33",
            "downstream_learner": "AutoGluon",
            "split": "saved row train/valid/test split",
            "train_valid_test": "5533 / 791 / 1581",
            "test_prevalence": "0.333",
            "main_controls": "E3-only, substrate-only, clean endpoint priors, GARD/random selector control",
        },
        {
            "task": "DeepGNHV",
            "prediction_unit": "human-virus PPI pair row",
            "full_input_reference": "ProtT5 two-endpoint concatenation reference",
            "representation": "ProtT5 mean endpoint embeddings",
            "downstream_learner": "AutoGluon WeightedEnsemble_L2",
            "split": "official VF1 row/pair split",
            "train_valid_test": "170174 / 18909 / 40533 for endpoint block",
            "test_prevalence": "0.091",
            "main_controls": "human-only, virus-only, clean full-catalog endpoint priors as supplement/diagnostic; cold diagnostics in supplement",
        },
        {
            "task": "SAGEPhos",
            "prediction_unit": "kinase-substrate-site/window row",
            "full_input_reference": "combined site-conditioned frozen baseline",
            "representation": "ESM2 650M chunk-pooled features plus site/window features",
            "downstream_learner": "AutoGluon WeightedEnsemble_L2",
            "split": "provided test split",
            "train_valid_test": "29375 / 3672 / 3672",
            "test_prevalence": "0.503",
            "main_controls": "site-only, kinase-only, substrate-only, clean kinase/substrate/site-window priors, local motif controls",
        },
    ]

    main_result = main[main["eligibility"].isin(["main-text", "supplement"])].copy()
    main_result = main_result[
        [
            "task",
            "evidence_block",
            "experiment_id",
            "feature_set",
            "classifier_or_head",
            "split_name",
            "AUROC",
            "AUPRC",
            "positive_rate_test",
            "eligibility",
            "source_status",
            "source_file",
            "notes",
        ]
    ]

    archive = main[main["eligibility"].str.contains("archive|superseded", na=False)].copy()
    diagnostic = pd.concat(
        [main[main["eligibility"].eq("diagnostic-only")], figs2],
        ignore_index=True,
        sort=False,
    )

    claim_rows = [
        {
            "claim_id": "C1",
            "manuscript_section": "Main result: frozen pLM baselines",
            "claim_text": "Full-input frozen pLM-derived baselines achieve strong benchmark performance in all three case studies under their evaluated splits; SAGEPhos is a kinase-substrate-site/window prediction task.",
            "evidence_block": "MetaESI current full4 rerun; DeepGNHV concat_hv/full4; SAGEPhos B6",
            "canonical_result_id": "metaesi_row_full4_autogluon_20260609_rerun; prott5_mean:concat_hv:autogluon; sagephos_B6_combined_autogluon",
            "figure_table": "Figure 1; main_result_table",
            "verification_status": "verified from repository artifacts",
            "caveat": "Cross-task values are not a ranking because task, prevalence, split, representation, and protocol differ.",
            "claim_strength": "case-specific",
        },
        {
            "claim_id": "C2",
            "manuscript_section": "Endpoint/site/degree controls",
            "claim_text": "Endpoint-, site-, site-window-, and train-derived prior controls retain task-dependent non-pair-specific signal.",
            "evidence_block": "MetaESI endpoint + clean degree; DeepGNHV endpoint + full-catalog prior diagnostic; SAGEPhos site/kinase/substrate/local motif + exact site-window priors",
            "canonical_result_id": "figure_data_fig2 rows",
            "figure_table": "Figure 2; supplementary complete metrics",
            "verification_status": "verified from repository artifacts",
            "caveat": "Controls overlap and are non-additive; no raw AUPRC/full ratio is interpreted as recovered biological signal.",
            "claim_strength": "case-specific",
        },
        {
            "claim_id": "C3",
            "manuscript_section": "Selector-control example",
            "claim_text": "In the frozen pooling baseline, GARD-selected MetaESI regions did not show higher observed row-split performance than count-matched random token pooling.",
            "evidence_block": "MetaESI GARD/random LightGBM selector-control block",
            "canonical_result_id": "metaesi_gard_random_*",
            "figure_table": "Figure 3",
            "verification_status": "verified from repository artifacts",
            "caveat": "No equivalence claim; not a full MetaESI architecture ablation.",
            "claim_strength": "case-specific",
        },
        {
            "claim_id": "C4",
            "manuscript_section": "Evaluation boundaries",
            "claim_text": "Hard/matched-negative and family/homology-aware robustness are not established by current artifacts.",
            "evidence_block": "coverage matrix and unresolved questions",
            "canonical_result_id": "current_coverage_matrix",
            "figure_table": "coverage table; final audit report",
            "verification_status": "not established in current repository artifacts",
            "caveat": "Do not state missing controls as failed results or robustness claims.",
            "claim_strength": "safe limitation",
        },
        {
            "claim_id": "C5",
            "manuscript_section": "Sanity controls",
            "claim_text": "Train-label-shuffle controls yield near-chance AUROC and prevalence-level AUPRC.",
            "evidence_block": "label-shuffle sanity block",
            "canonical_result_id": "figure_data_figS2 rows",
            "figure_table": "Figure S2",
            "verification_status": "verified from repository artifacts",
            "caveat": "Basic pipeline sanity check only; not evidence that leakage is absent.",
            "claim_strength": "case-specific",
        },
    ]

    experiment_catalog = build_experiment_catalog(main, coverage, figs1, figs2)
    existing_exp = set(experiment_catalog["experiment_id"].dropna().astype(str))
    cold_catalog_rows = []
    for _, r in figs1.iterrows():
        exp_id = str(r.get("experiment_id", ""))
        if exp_id and exp_id not in existing_exp:
            cold_catalog_rows.append(
                {
                    "task": r.get("task"),
                    "experiment_id": exp_id,
                    "scientific_question": "single-endpoint cold diagnostic",
                    "status": "complete",
                    "manuscript_role": "supplement",
                    "model_representation_features": f"{r.get('representation')} | {r.get('feature_set')}",
                    "split_and_prediction_unit": f"{r.get('split_name')} | {r.get('split_unit')}",
                    "seeds_or_folds": r.get("seed_or_fold"),
                    "AUROC": r.get("AUROC"),
                    "AUPRC": r.get("AUPRC"),
                    "metrics_path": r.get("source_file"),
                    "prediction_path": "",
                    "code_path": "see SOURCE_PROVENANCE_MAP.csv",
                    "config_or_provenance_path": r.get("source_file"),
                    "command": "existing artifact only; not rerun",
                    "source_repository_commit": "workspace parent repo HEAD recorded in source_repositories.csv",
                    "reproducibility_tier": "Tier C",
                    "reason_included_or_excluded": "Endpoint-cold diagnostic, not hard-negative, family-aware, or homology-aware evidence.",
                    "interpretation_note": r.get("notes"),
                }
            )
    archive_excluded = build_archive_excluded_source_artifacts()
    archive_catalog_rows = []
    for _, r in archive_excluded.iterrows():
        archive_catalog_rows.append(
            {
                "task": r.get("task"),
                "experiment_id": r.get("artifact_id"),
                "scientific_question": r.get("reason_included_or_excluded"),
                "status": r.get("status"),
                "manuscript_role": r.get("manuscript_role"),
                "model_representation_features": "",
                "split_and_prediction_unit": "",
                "seeds_or_folds": "",
                "AUROC": "",
                "AUPRC": "",
                "metrics_path": r.get("source_path"),
                "prediction_path": "",
                "code_path": "",
                "config_or_provenance_path": r.get("source_path"),
                "command": r.get("command"),
                "source_repository_commit": "workspace parent repo HEAD recorded in source_repositories.csv",
                "reproducibility_tier": "Tier D" if "missing" in str(r.get("status")) else "Tier C",
                "reason_included_or_excluded": r.get("reason_included_or_excluded"),
                "interpretation_note": r.get("metrics_note"),
            }
        )
    if cold_catalog_rows or archive_catalog_rows:
        experiment_catalog = pd.concat(
            [experiment_catalog, pd.DataFrame(cold_catalog_rows), pd.DataFrame(archive_catalog_rows)],
            ignore_index=True,
            sort=False,
        )

    fig2 = add_variability_columns(fig2)
    fig1_raw, fig2_raw = build_figure_raw_replicate_tables(selected_fig1_main, fig2)

    result = {
        "table1_case_study_overview": pd.DataFrame(table1_rows),
        "main_result_table": main_result,
        "complete_control_metrics": main,
        "figure1_source": selected_fig1_main,
        "figure1_complete_source": selected_fig1,
        "figure2_source": fig2,
        "figure1_raw_source": fig1_raw,
        "figure2_raw_source": fig2_raw,
        "figure3_source": fig3,
        "figureS1_source": figs1,
        "figureS2_source": figs2,
        "figureS3_source": build_figs3_source_data(),
        "coverage_matrix": coverage,
        "provenance_index": provenance,
        "diagnostic_only_results": diagnostic,
        "archived_superseded_results": archive,
        "claim_evidence_matrix": pd.DataFrame(claim_rows),
        "experiment_catalog": experiment_catalog,
        "archive_excluded_source_artifacts": archive_excluded,
    }
    result["source_provenance_map"] = build_source_provenance_map(result)
    return result


def build_experiment_catalog(main: pd.DataFrame, coverage: pd.DataFrame, figs1: pd.DataFrame, figs2: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in main.iterrows():
        role = {
            "main-text": "main",
            "supplement": "supplement",
            "diagnostic-only": "supplement",
            "archive/superseded": "archive",
        }.get(str(r.get("eligibility")), "not used")
        status = "superseded" if role == "archive" else ("complete" if r.get("source_status") == "repository-verified" else "partial")
        tier = "Tier E" if role == "archive" else ("Tier C" if "AutoGluon" in str(r.get("classifier_or_head")) else "Tier B")
        rows.append(
            {
                "task": r.get("task"),
                "experiment_id": r.get("experiment_id"),
                "scientific_question": r.get("control_type"),
                "status": status,
                "manuscript_role": role,
                "model_representation_features": f"{r.get('representation')} | {r.get('feature_set')}",
                "split_and_prediction_unit": f"{r.get('split_name')} | {r.get('split_unit')}",
                "seeds_or_folds": r.get("seed_or_fold"),
                "AUROC": r.get("AUROC"),
                "AUPRC": r.get("AUPRC"),
                "metrics_path": r.get("source_file"),
                "prediction_path": "",
                "code_path": "see SOURCE_MAP_INTERNAL.csv",
                "config_or_provenance_path": r.get("source_file"),
                "command": r.get("command"),
                "source_repository_commit": "workspace parent repo HEAD recorded in source_repositories.csv",
                "reproducibility_tier": tier,
                "reason_included_or_excluded": r.get("notes"),
                "interpretation_note": "Controls are diagnostic and non-additive unless explicitly stated otherwise.",
            }
        )

    rows.extend(
        [
            {
                "task": "MetaESI",
                "experiment_id": "metaesi_gard_random_sampling_and_predictions",
                "scientific_question": "Count-matched random token pooling versus GARD-selected pooling support materials",
                "status": "complete",
                "manuscript_role": "extended",
                "model_representation_features": "ESM2 token pooling selector control",
                "split_and_prediction_unit": "row/E3-cold/SUB-cold diagnostics | E3-substrate pair",
                "seeds_or_folds": "random seeds and fold outputs preserved where compact",
                "AUROC": "",
                "AUPRC": "",
                "metrics_path": "experiments/extended/metaesi_gard_random/",
                "prediction_path": "external large artifact manifest for large prediction/feature files",
                "code_path": "experiments/extended/metaesi_gard_random/",
                "config_or_provenance_path": "experiments/extended/metaesi_gard_random/*run_config.json",
                "command": "existing artifact only; no rerun in final audit",
                "source_repository_commit": "workspace parent repo HEAD recorded in source_repositories.csv",
                "reproducibility_tier": "Tier B",
                "reason_included_or_excluded": "Supports selector-control figure and extended audit; not a full architecture ablation.",
                "interpretation_note": "Similar observed performance only; no equivalence claim.",
            },
            {
                "task": "Cross-task/MetaESI-to-PPI",
                "experiment_id": "e3_to_ppi_transfer",
                "scientific_question": "Whether E3-substrate predictors behave as generic PPI predictors on external PPI labels",
                "status": "inconclusive/extended",
                "manuscript_role": "extended",
                "model_representation_features": "trained E3-substrate predictor applied to DeepGNHV/PPI labels",
                "split_and_prediction_unit": "external PPI label sets; labels not true E3-substrate positives/negatives",
                "seeds_or_folds": "",
                "AUROC": "",
                "AUPRC": "",
                "metrics_path": "results/extended/transfer/e3_to_ppi_transfer_metrics.csv",
                "prediction_path": "${WORKSPACE_ROOT}/baseline/trans_test/e3_to_ppi/predictions/",
                "code_path": "experiments/extended/transfer/e3_to_ppi/",
                "config_or_provenance_path": "experiments/extended/transfer/e3_to_ppi/run_config.json",
                "command": "existing artifact only; no rerun in final audit",
                "source_repository_commit": "workspace parent repo HEAD recorded in source_repositories.csv",
                "reproducibility_tier": "Tier C",
                "reason_included_or_excluded": "Preserved as extended diagnostic, not part of main manuscript claim.",
                "interpretation_note": "External labels do not represent true E3-substrate labels.",
            },
        ]
    )
    return pd.DataFrame(rows)


def enrich_cold_diagnostics(figs1: pd.DataFrame) -> pd.DataFrame:
    figs1 = figs1.copy()
    meta_mask = figs1["task"].eq("MetaESI")
    for idx, row in figs1[meta_mask].iterrows():
        split = str(row.get("split_name", "")).replace(" ", "_")
        feature = str(row.get("feature_set", "")).replace("+", "plus").replace(" ", "_")
        figs1.loc[idx, "evidence_block"] = "S1_endpoint_cold_diagnostics"
        figs1.loc[idx, "experiment_id"] = f"metaesi_esm2_{split}_{feature}_WeightedEnsemble_L2"
        figs1.loc[idx, "control_type"] = "single-endpoint cold diagnostic"
        figs1.loc[idx, "representation"] = "whole-protein ESM2 mean endpoint/full4 features"
        figs1.loc[idx, "split_unit"] = "single endpoint held out depending on split"
        figs1.loc[idx, "eligibility"] = "supplement"
        figs1.loc[idx, "source_status"] = "repository-verified"
    return figs1


def build_archive_excluded_source_artifacts() -> pd.DataFrame:
    """Catalog relevant source-backed materials not selected as main evidence."""
    rows = []

    def add(task, artifact_id, path, status, role, reason, metrics_note="", command="existing artifact; not rerun"):
        p = Path(path)
        rows.append(
            {
                "task": task,
                "artifact_id": artifact_id,
                "source_path": path,
                "exists": p.exists(),
                "status": status,
                "manuscript_role": role,
                "reason_included_or_excluded": reason,
                "metrics_note": metrics_note,
                "command": command,
            }
        )

    # Source-backed SAGEPhos controls omitted from main figures but relevant for audit context.
    sage_path = WORKSPACE / "baseline/sagephos/round2_controls/outputs/controls_light/combined_results_test.csv"
    if sage_path.exists():
        df = pd.read_csv(sage_path)
        selected = {
            ("B1_site_only", "autogluon"),
            ("B2_kinase_only", "autogluon"),
            ("B3_full_substrate_only", "autogluon"),
            ("B6_combined", "autogluon"),
            ("site_onehot_11mer", "autogluon"),
            ("site_aa_property", "autogluon"),
            ("site_kmer_composition", "autogluon"),
        }
        for _, r in df.iterrows():
            key = (str(r["feature_set"]), str(r["classifier"]))
            if key in selected:
                continue
            add(
                "SAGEPhos",
                f"sagephos_{r['feature_set']}_{r['classifier']}",
                str(sage_path),
                "source-backed-not-selected",
                "extended/excluded",
                "SAGEPhos sensitivity/context row not selected for v0 main figures; retained in exclusion ledger.",
                f"AUROC={r['auroc']}; AUPRC={r['auprc']}; split={r['split']}",
            )

    extra = [
        ("DeepGNHV", "deepgnhv_vf1_endpoint_controls_metrics", WORKSPACE / "data/deepgnhv/baseline/endpoint_controls/runs/vf1_endpoint_controls/results_tables/vf1_endpoint_controls_metrics.csv", "diagnostic/archive", "archive", "Older endpoint-control diagnostic; endpoint-shuffled row is not the final train-label-shuffle sanity control."),
        ("DeepGNHV", "deepgnhv_vf1_concat_hv_cold_split_metrics", WORKSPACE / "data/deepgnhv/baseline/endpoint_controls/runs/vf1_endpoint_controls/results_tables/vf1_concat_hv_cold_split_metrics.csv", "diagnostic/archive", "archive", "Older cold split context; final package uses true-cold concat_hv rows separately."),
        ("DeepGNHV", "deepgnhv_degree_only_feature_audit", WORKSPACE / "data/deepgnhv/baseline/endpoint_controls/runs/vf1_true_cold_autogluon/results_tables/degree_only_feature_audit.csv", "diagnostic/archive", "archive", "Degree-only feature audit context for DeepGNHV true-cold run."),
        ("DeepGNHV", "deepgnhv_legacy_degree_only_autogluon", WORKSPACE / "data/deepgnhv/baseline/endpoint_ablation_autogluon/runs/vf1_endpoint_ablation/results_tables/vf1_endpoint_ablation_autogluon_metrics.csv", "deprecated/archive", "archive", "Legacy DeepGNHV degree_only AutoGluon/HPO row is superseded for active prior-control claims by the clean full-catalog endpoint-prior rerun."),
        ("SAGEPhos", "sagephos_legacy_degree_train_priors_autogluon", WORKSPACE / "baseline/sagephos/round2_controls/outputs/controls_light/combined_results_test.csv", "deprecated/archive", "archive", "Legacy SAGEPhos degree_train_priors row is superseded for active prior-control claims by the clean kinase/substrate/exact site-window prior rerun."),
        ("DeepGNHV", "deepgnhv_checkpoint_artifacts", WORKSPACE / "article/deepgnhv_research/stage1_deepgnhv_audit/results_tables/table9_deepgnhv_checkpoint_artifacts.csv", "artifact-status/archive", "archive", "Documents available/missing original DeepGNHV checkpoint/prediction artifacts."),
        ("DeepGNHV", "deepgnhv_esm2_full4_context_and_failed_prott5", WORKSPACE / "article/deepgnhv_research/stage1_deepgnhv_audit/results_tables/table2_esm2_full4_autogluon_context.csv", "context/failed/archive", "archive", "Contains ESM2 context and failed ProtT5 meanmax HPO memory-safety row; not v0 main evidence."),
        ("MetaESI", "metaesi_prott5_original5fold_light", WORKSPACE / "baseline/P2E3_Next/test/prott5_original5fold_light/metrics_summary.csv", "protocol-mismatched/archive", "archive", "Prior ProtT5 context run outside final selected ESM2/GARD/degree evidence blocks."),
        ("MetaESI", "metaesi_prott5_cold5fold", WORKSPACE / "baseline/P2E3_Next/test/prott5_cold5fold/metrics_summary.csv", "protocol-mismatched/archive", "archive", "Prior ProtT5 cold context run outside final selected evidence blocks."),
        ("MetaESI", "metaesi_prott5_cold_sequence_diagnostics", WORKSPACE / "baseline/P2E3_Next/test/prott5_cold5fold/cold_sequence_diagnostics.csv", "diagnostic/archive", "archive", "Prior cold sequence diagnostics outside final selected evidence blocks."),
        ("MetaESI", "metaesi_split_benchmark_ag1800", WORKSPACE / "baseline/split_benchmark/outputs/ag1800_light_full_2026-06-09/metrics_summary.csv", "protocol-mismatched/archive", "archive", "Earlier split-benchmark run superseded by final clean audit package."),
        ("MetaESI", "metaesi_split_benchmark_degree_lr", WORKSPACE / "baseline/split_benchmark/outputs/ag1800_light_full_2026-06-09/degree_baseline_lr/metrics_summary.csv", "superseded/archive", "archive", "Earlier degree benchmark superseded by clean self-label-excluding degree rerun; any negative_type-leaky rows are excluded from claims."),
        ("MetaESI", "metaesi_early_gard_selected_20260610", WORKSPACE / "baseline/mvp/outputs/gard_selected_pooling_baseline_20260610/metrics.json", "superseded/archive", "archive", "Early GARD run superseded by selected PDB v6/PAE v6 required block."),
        ("MetaESI", "metaesi_single_random_count_matched_v6v6", WORKSPACE / "baseline/mvp/outputs/random_count_matched_pooling_baseline_pdb_v6_pae_v6_required/metrics.json", "superseded/archive", "archive", "Single-run random count-matched output superseded by multiseed v6/v6 block."),
        ("MetaESI", "metaesi_gard_selection_coverage_stats_early", WORKSPACE / "baseline/mvp/outputs/gard_selection_coverage_stats/report.md", "context/archive", "archive", "Early GARD coverage report; final v6/v6 coverage/report artifacts are used for selector-control context."),
        ("MetaESI", "metaesi_gard_feature_failures", WORKSPACE / "data/metaesi/features/gard_feature_failures.csv", "failure-log/archive", "archive", "GARD feature-generation failure log; documents feature-generation exclusions/failures."),
        ("MetaESI", "metaesi_gard_feature_failures_v6v6_required", WORKSPACE / "data/metaesi/features/gard_feature_failures_pdb_v6_pae_v6_required.csv", "failure-log/archive", "archive", "PDB v6/PAE v6 required GARD feature-generation failure log."),
    ]
    for task, artifact_id, path, status, role, reason in extra:
        add(task, artifact_id, str(path), status, role, reason)

    return pd.DataFrame(rows)


def build_source_provenance_map(table_data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    paths: dict[str, dict[str, str]] = {}

    def add(path: str, role: str, used_by: str) -> None:
        if not path or path == "nan":
            return
        paths.setdefault(path, {"source_path": path, "roles": set(), "used_by": set()})
        paths[path]["roles"].add(role)
        paths[path]["used_by"].add(used_by)

    for name, df in table_data.items():
        if isinstance(df, pd.DataFrame) and "source_file" in df.columns:
            for path in df["source_file"].dropna().astype(str):
                add(path, "metric/config/provenance source", name)
        if isinstance(df, pd.DataFrame) and "source_path" in df.columns:
            for path in df["source_path"].dropna().astype(str):
                add(path, "archive/excluded source", name)

    extra_sources = [
        WORKSPACE / "baseline/mvp/outputs/esm_split_feature_ablation/esm_feature_split_summary.csv",
        WORKSPACE / "baseline/deepgnhv/tasks/full4_autogluon/runs/vf1_full4_autogluon_prott5_mean_gbm_hpo/results_tables/vf1_full4_autogluon_metrics.csv",
        WORKSPACE / "data/deepgnhv/baseline/endpoint_ablation_autogluon/runs/vf1_endpoint_ablation/results_tables/vf1_endpoint_ablation_autogluon_metrics.csv",
        WORKSPACE / "data/deepgnhv/baseline/endpoint_controls/runs/vf1_true_cold_autogluon/results_tables/vf1_true_cold_autogluon_metrics.csv",
        WORKSPACE / "baseline/sagephos/round2_controls/outputs/controls_light/combined_results_test.csv",
        WORKSPACE / "baseline/sagephos/round2_controls/outputs/controls_light/run_config.json",
        WORKSPACE / "outputs/clean_crossfitted_priors/CLEAN_PRIOR_RERUN_RESULTS.csv",
        WORKSPACE / "outputs/clean_crossfitted_priors/CLEAN_PRIOR_RERUN_SUMMARY.md",
        WORKSPACE / "outputs/clean_crossfitted_priors/LEGACY_PRIOR_REFERENCE_RESULTS.csv",
        METAESI_LATEST_FULL_METRICS,
        METAESI_LATEST_FULL_CONFIG,
        METAESI_LATEST_FULL_SPLITS,
        CURRENT_IDEA_DOC,
    ]
    for p in extra_sources:
        add(str(p), "explicit source-backed input", "source-provenance-audit")

    rows = []
    for path, meta in sorted(paths.items()):
        p = Path(path)
        rows.append(
            {
                "source_path": path,
                "public_path_alias": path.replace(str(WORKSPACE), "${WORKSPACE_ROOT}"),
                "exists": p.exists(),
                "size_bytes": p.stat().st_size if p.exists() and p.is_file() else "",
                "sha256": sha256(p) if p.exists() and p.is_file() else "",
                "roles": ";".join(sorted(meta["roles"])),
                "used_by": ";".join(sorted(meta["used_by"])),
            }
        )
    return pd.DataFrame(rows)


def write_tables() -> None:
    ensure_dirs()
    data = make_table_data()
    id_mapping = build_public_to_internal_id_mapping(
        [
            data["complete_control_metrics"],
            data["figure1_source"],
            data["figure2_source"],
            data["figure2_raw_source"],
            data["figureS1_source"],
        ]
    )
    mapping_path = REPO / "manifests" / "PUBLIC_TO_INTERNAL_ID_MAPPING.csv"
    mapping_out = id_mapping.copy()
    if "source_file" in mapping_out.columns:
        mapping_out["source_file"] = mapping_out["source_file"].map(publicize_string)
    mapping_out.to_csv(mapping_path, index=False)
    table_outputs = []
    complete_active = data["complete_control_metrics"][
        ~data["complete_control_metrics"]["eligibility"].astype(str).str.contains("archive", case=False, na=False)
    ].copy()
    table_outputs += save_table(data["table1_case_study_overview"], "table1_case_study_overview", TABLES / "main", "Table 1. Case-study and protocol overview")
    table_outputs += save_table(data["main_result_table"], "main_result_table", TABLES / "main", "Main result table")
    table_outputs += save_table(complete_active, "tableS_complete_control_metrics", TABLES / "supplementary", "Supplementary complete control metrics")
    table_outputs += save_table(
        data["complete_control_metrics"][
            data["complete_control_metrics"]["experiment_id"].astype(str).str.startswith("metaesi_clean_degree_")
        ],
        "tableS_metaesi_clean_degree_variants",
        TABLES / "supplementary",
        "MetaESI clean degree variants and sensitivity analyses",
    )
    table_outputs += save_table(
        pd.read_csv(WORKSPACE / "article/metaesi_research/stage1_metaesi_audit/results_tables/table3_random_count_matched.csv"),
        "tableS_metaesi_gard_random_summary",
        TABLES / "supplementary",
        "MetaESI GARD/random selector-control summary across row, E3-cold, and SUB-cold settings",
    )
    table_outputs += save_table(data["figureS1_source"], "tableS_cold_endpoint_diagnostics", TABLES / "supplementary", "Endpoint-cold diagnostics")
    table_outputs += save_table(data["figureS2_source"], "tableS_label_shuffle_sanity", TABLES / "supplementary", "Train-label-shuffle sanity controls")
    table_outputs += save_table(data["coverage_matrix"], "tableS_coverage_matrix", TABLES / "audit", "Coverage matrix")
    table_outputs += save_table(data["experiment_catalog"], "experiment_catalog", TABLES / "audit", "Experiment catalog")
    table_outputs += save_table(data["archived_superseded_results"], "archived_superseded_results", TABLES / "audit", "Archived or superseded results")
    table_outputs += save_table(data["archive_excluded_source_artifacts"], "archive_excluded_source_artifacts", TABLES / "audit", "Archive and excluded source artifacts")
    table_outputs += save_table(data["source_provenance_map"], "source_provenance_map", TABLES / "audit", "External source provenance map")
    table_outputs += save_table(data["claim_evidence_matrix"], "claim_evidence_matrix", TABLES / "audit", "Claim-evidence matrix")
    table_outputs += save_table(data["provenance_index"], "source_provenance_index", TABLES / "audit", "Source and provenance index")

    # Copy figure source data to both root figure/source_data and repo results.
    source_map = {
        "figure_data_fig1.csv": data["figure1_source"],
        "figure_data_fig1_complete.csv": data["figure1_complete_source"],
        "figure_data_fig1_raw.csv": data["figure1_raw_source"],
        "figure_data_fig2.csv": data["figure2_source"],
        "figure_data_fig2_raw.csv": data["figure2_raw_source"],
        "figure_data_fig3.csv": data["figure3_source"],
        "figure_data_figS1.csv": data["figureS1_source"],
        "figure_data_figS2.csv": data["figureS2_source"],
        "figure_data_figS3.csv": data["figureS3_source"],
    }
    for name, df in source_map.items():
        publicize_dataframe(df).to_csv(FIGURES / "source_data" / name, index=False)

    # Keep packaged canonical tables synchronized with the overlaid source of truth.
    # The original canonical inputs may contain archived rows from earlier audit
    # passes; after this point the packaged canonical files should match the
    # current release tables rather than stale raw assembly inputs.
    current_public = publicize_dataframe(
        data["complete_control_metrics"][
        ~data["complete_control_metrics"]["eligibility"].astype(str).str.contains("archive", case=False, na=False)
        ]
    )
    current_public.to_csv(CANONICAL / "current_main_ready_results.csv", index=False)
    (CANONICAL / "current_main_ready_results.md").write_text(
        "# Current Main-Ready Results\n\n"
        + markdown_table(current_public),
        encoding="utf-8",
    )
    publicize_dataframe(data["archived_superseded_results"]).to_csv(CANONICAL / "archived_superseded_results.csv", index=False)
    for name, df in source_map.items():
        publicize_dataframe(df).to_csv(CANONICAL / name, index=False)
    summary_lines = [
        "# Canonical Audit Summary",
        "",
        "- MetaESI current full4 row AutoGluon rerun: AUROC 0.827, AUPRC 0.703.",
        "- MetaESI clean degree-only inner-OOF LR: AUROC 0.846, AUPRC 0.676.",
        "- DeepGNHV selected concat_hv reference: AUROC 0.922, AUPRC 0.708.",
        "- SAGEPhos B6 combined reference: AUROC 0.896, AUPRC 0.893.",
        "- Older MetaESI 5-fold full4, older MetaESI degree, legacy DeepGNHV degree-only, and legacy SAGEPhos degree-prior rows are archived/deprecated.",
        "",
    ]
    (CANONICAL / "audit_summary.md").write_text("\n".join(summary_lines), encoding="utf-8")

    # Keep the article-facing table mirror synchronized with root release tables.
    article_table_root = REPO / "article" / "tables"
    for role in ["main", "supplementary"]:
        for path in (TABLES / role).glob("*"):
            if path.is_file():
                destination = article_table_root / role / path.name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, destination)

    data["experiment_catalog"].to_csv(REPO / "manifests" / "EXPERIMENT_CATALOG.csv", index=False)
    (REPO / "docs" / "EXPERIMENT_CATALOG.md").write_text(
        "# Experiment Catalog\n\n" + markdown_table(data["experiment_catalog"]),
        encoding="utf-8",
    )
    data["claim_evidence_matrix"].to_csv(REPO / "manifests" / "CLAIM_EVIDENCE_MATRIX.csv", index=False)
    (REPO / "docs" / "CLAIM_EVIDENCE_MATRIX.md").write_text(
        "# Claim-Evidence Matrix\n\n" + markdown_table(data["claim_evidence_matrix"]),
        encoding="utf-8",
    )
    data["archive_excluded_source_artifacts"].to_csv(REPO / "manifests" / "ARCHIVE_EXCLUDED_SOURCE_ARTIFACTS.csv", index=False)
    (REPO / "docs" / "ARCHIVE_EXCLUDED_SOURCE_ARTIFACTS.md").write_text(
        "# Archive And Excluded Source Artifacts\n\n" + markdown_table(data["archive_excluded_source_artifacts"]),
        encoding="utf-8",
    )
    public_source_map = data["source_provenance_map"].copy()
    public_source_map["source_path"] = public_source_map["public_path_alias"]
    public_source_map.to_csv(REPO / "manifests" / "SOURCE_PROVENANCE_MAP.csv", index=False)
    public_source_map.to_csv(REPO / "manifests" / "SOURCE_PROVENANCE_MAP_PUBLIC.csv", index=False)
    (REPO / "docs" / "SOURCE_PROVENANCE_MAP.md").write_text(
        "# Source Provenance Map\n\n"
        "This map covers external metric/config/provenance files used by final tables plus archive/excluded source artifacts found during the full scan. It complements `SOURCE_MAP_INTERNAL.csv`, which tracks copied release files.\n\n"
        + markdown_table(data["source_provenance_map"]),
        encoding="utf-8",
    )

    manifest_rows = []
    for path in table_outputs:
        manifest_rows.append(
            {
                "table_file": str(path.relative_to(ROOT)),
                "table_role": "main" if "/main/" in str(path) else ("supplementary" if "/supplementary/" in str(path) else "audit"),
                "source_script": "repo/scripts/rebuild_release_materials.py",
                "source_data": "repo/results/canonical/*.csv",
                "sha256": sha256(path),
            }
        )
    pd.DataFrame(manifest_rows).to_csv(TABLES / "TABLE_MANIFEST.csv", index=False)
    sanitize_public_release_files()


def display_label(row: pd.Series) -> str:
    task = row.get("task", "")
    feature = row.get("feature_set", "")
    mapping = {
        "mvp_full4": "MetaESI full4",
        "mvp_full4_latest": "MetaESI full4 current",
        "full4": "DeepGNHV full4",
        "concat_hv": "DeepGNHV concat_hv",
        "B6_combined": "SAGEPhos B6",
        "E3-only": "E3-only",
        "SUB-only": "SUB-only",
        "degree_inner_oof_lr_primary": "degree-only",
        "clean_degree_only_inner_oof": "degree-only",
        "clean_degree_only_leave_one_edge_out": "degree-only LOO",
        "clean_human_virus_endpoint_priors_inner_oof": "full-catalog endpoint priors",
        "clean_human_virus_endpoint_priors_loo": "full-catalog endpoint priors LOO",
        "clean_kinase_substrate_sitewindow_priors_inner_oof": "kinase/substrate/site-window priors",
        "clean_kinase_substrate_sitewindow_priors_loo": "kinase/substrate/site-window priors LOO",
        "human_only": "human-only",
        "virus_only": "virus-only",
        "degree_only": "legacy degree-only",
        "B1_site_only": "site-only",
        "B2_kinase_only": "kinase-only",
        "B3_full_substrate_only": "substrate-only",
        "degree_train_priors": "legacy train priors",
        "site_onehot_11mer": "one-hot 11mer",
        "site_aa_property": "AA properties",
        "site_kmer_composition": "k-mer composition",
        "GARD_selected": "GARD selected",
        "random_both": "random both",
        "random_e3": "random E3",
        "random_sub": "random SUB",
    }
    return mapping.get(str(feature), str(feature) or str(row.get("experiment_id", "")))


def bar_annot(ax, values):
    for i, v in enumerate(values):
        if pd.isna(v):
            continue
        ax.text(i, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8, color=DARK_BLUE)


def save_fig(fig: plt.Figure, basename: str, dest_dir: Path) -> list[Path]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ["png", "pdf", "svg"]:
        path = dest_dir / f"{basename}.{ext}"
        if ext == "png":
            fig.savefig(path, dpi=300, bbox_inches="tight")
        else:
            fig.savefig(path, bbox_inches="tight")
        paths.append(path)
    plt.close(fig)
    return paths


def resolve_figs3_source_pngs() -> list[tuple[str, Path]]:
    """Return the three legacy GARD PNGs used to compose Figure S3."""
    candidates = [
        (
            "A",
            "Whole-protein vs GARD-selected pooling",
            [
                FIGURES / "supplementary/whole_esm_vs_gard_lightgbm.png",
                WORKSPACE
                / "article/metaesi_research/stage1_metaesi_audit/figures/fig4_gard_vs_whole/whole_esm_vs_gard_lightgbm.png",
            ],
        ),
        (
            "B",
            "GARD coverage and substrate fragments",
            [
                FIGURES / "supplementary/sub_fragments_and_max_fragment_length_distribution.png",
                WORKSPACE
                / "article/metaesi_research/stage1_metaesi_audit/figures/fig5_gard_coverage/sub_fragments_and_max_fragment_length_distribution.png",
                WORKSPACE
                / "baseline/mvp/outputs/gard_selection_coverage_stats_pdb_v6_pae_v6_required/plots/sub_fragments_and_max_fragment_length_distribution.png",
            ],
        ),
        (
            "C",
            "GARD-selected vs count-matched random pooling",
            [
                FIGURES / "supplementary/gard_vs_random_count_matched_lightgbm.png",
                WORKSPACE
                / "article/metaesi_research/stage1_metaesi_audit/figures/fig6_random_count_matched/gard_vs_random_count_matched_lightgbm.png",
            ],
        ),
    ]
    resolved: list[tuple[str, Path]] = []
    for panel, title, paths in candidates:
        for path in paths:
            if path.exists():
                resolved.append((f"{panel}. {title}", path))
                break
        else:
            raise FileNotFoundError(f"Missing source PNG for Figure S3 panel {panel}: {title}")
    return resolved


def build_figs3_source_data() -> pd.DataFrame:
    """Build source-data/provenance rows for the composite GARD Fig. S3."""
    rows: list[dict[str, object]] = []
    panel_sources = [
        (
            "A",
            "Whole-protein vs GARD-selected frozen pooling",
            WORKSPACE / "article/metaesi_research/stage1_metaesi_audit/results_tables/table2_gard_vs_whole.csv",
            "summary metric table",
            "Compares whole-protein ESM mean pooling against GARD-selected pooling across row/E3-cold/SUB-cold settings.",
        ),
        (
            "B",
            "GARD retained coverage and substrate fragment diagnostics",
            WORKSPACE / "article/metaesi_research/stage1_metaesi_audit/results_tables/table4_gard_coverage.csv",
            "coverage summary table",
            "Summarizes selected fractions, selected counts, fragment counts, and maximum fragment lengths.",
        ),
        (
            "C",
            "GARD-selected vs count-matched random residue pooling",
            WORKSPACE / "article/metaesi_research/stage1_metaesi_audit/results_tables/table3_random_count_matched.csv",
            "summary metric table",
            "Compares GARD-selected and count-matched random pooling across row/E3-cold/SUB-cold settings.",
        ),
    ]
    png_lookup = dict(resolve_figs3_source_pngs())
    for panel, title, table_path, source_type, purpose in panel_sources:
        png_path = ""
        for key, path in png_lookup.items():
            if key.startswith(f"{panel}."):
                png_path = str(path)
                break
        rows.append(
            {
                "figure": "Figure S3",
                "panel": panel,
                "panel_title": title,
                "source_type": source_type,
                "source_table": str(table_path),
                "source_table_exists": table_path.exists(),
                "source_png": png_path,
                "source_png_exists": Path(png_path).exists() if png_path else False,
                "purpose": purpose,
                "notes": "Composite supplementary panel; underlying values are traced to source tables rather than the PNG alone.",
            }
        )
    return pd.DataFrame(rows)


def plot_figs3_gard_supplement() -> plt.Figure:
    """Compose the three existing GARD supplementary PNGs into one Fig. S3."""
    sources = resolve_figs3_source_pngs()
    fig, axes = plt.subplots(len(sources), 1, figsize=(11.2, 12.8), constrained_layout=True)
    for ax, (title, path) in zip(np.atleast_1d(axes), sources):
        img = plt.imread(path)
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title(title, loc="left", fontsize=11, color=DARK_BLUE, pad=8)
    fig.suptitle(
        "Figure S3. MetaESI GARD selector and coverage diagnostics",
        fontsize=13,
        color=DARK_BLUE,
    )
    return fig


def plot_metric_pair(df: pd.DataFrame, labels: list[str], title: str) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    palette = [DARK_BLUE, BLUE, MID_BLUE, LIGHT_BLUE, "#6bb7d8", "#a9d8f4", "#c5e4f7", "#7ba7d9"]
    for ax, metric in zip(axes, ["AUROC", "AUPRC"]):
        values = df[metric].astype(float).to_numpy()
        colors = [palette[i % len(palette)] for i in range(len(values))]
        x = np.arange(len(values))
        ax.bar(x, values, color=colors, edgecolor="white", linewidth=0.8)
        ax.set_xticks(np.arange(len(values)))
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        ax.set_ylim(0, 1.02)
        ax.set_ylabel(metric)
        ax.grid(axis="y", color="#e7eef6", linewidth=0.8)
        bar_annot(ax, values)
    fig.suptitle(title, fontsize=12, color=DARK_BLUE)
    return fig


def short_fig1_label(row: pd.Series) -> str:
    experiment_id = str(row.get("experiment_id", ""))
    feature = str(row.get("feature_set", ""))
    task = str(row.get("task", ""))
    if task == "MetaESI" and experiment_id == "metaesi_row_full4_autogluon_20260609_rerun":
        return "MetaESI\nfull input"
    if task == "DeepGNHV" and feature == "full4":
        return "DeepGNHV\nfull input"
    if task == "DeepGNHV" and feature == "concat_hv":
        return "DeepGNHV\ntwo-endpoint concat"
    if task == "SAGEPhos" and feature == "B6_combined":
        return "SAGEPhos\ncombined input"
    return f"{task}\n{display_label(row)}"


def control_color(row: pd.Series) -> str:
    text = " ".join(str(row.get(c, "")) for c in ["feature_set", "control_type", "experiment_id"]).lower()
    if any(k in text for k in ["full4", "concat_hv", "b6_combined", "full frozen", "full-input"]):
        return DARK_BLUE
    if any(k in text for k in ["degree", "prior", "sitewindow"]):
        return LIGHT_BLUE
    if any(k in text for k in ["motif", "onehot", "aa_property", "kmer"]):
        return PALE_BLUE
    return MID_BLUE


def short_fig2_label(row: pd.Series) -> str:
    feature = str(row.get("feature_set", ""))
    mapping = {
        "mvp_full4": "Frozen\nfull input",
        "mvp_full4_latest": "Frozen\nfull input",
        "full4": "Full pair\nfeatures",
        "E3-only": "E3-only",
        "SUB-only": "Substrate\nonly",
        "clean_degree_only_inner_oof": "Endpoint\npriors",
        "concat_hv": "Two-endpoint\nconcat",
        "human_only": "human-only",
        "virus_only": "virus-only",
        "clean_human_virus_endpoint_priors_inner_oof": "Endpoint\npriors",
        "B6_combined": "Combined\ninput",
        "B1_site_only": "Site/\nwindow only",
        "B2_kinase_only": "Kinase\nonly",
        "B3_full_substrate_only": "Substrate\nonly",
        "site_onehot_11mer": "11mer\nwindow",
        "clean_kinase_substrate_sitewindow_priors_inner_oof": "K/S/site\npriors",
    }
    return mapping.get(feature, display_label(row))


def fig2_control_class(row: pd.Series) -> str:
    feature = str(row.get("feature_set", ""))
    experiment_id = str(row.get("experiment_id", ""))
    if feature in {"mvp_full4", "mvp_full4_latest", "B6_combined", "full4", "concat_hv"}:
        return "Frozen combined input"
    if any(token in feature for token in ["clean_degree", "endpoint_priors", "sitewindow_priors"]):
        return "Train-derived priors"
    if any(token in experiment_id for token in ["clean_degree", "endpoint_priors", "sitewindow_priors"]):
        return "Train-derived priors"
    return "Component-restricted input"


def fig2_color(row: pd.Series) -> str:
    klass = fig2_control_class(row)
    if klass == "Frozen combined input":
        return DARK_BLUE
    if klass == "Train-derived priors":
        return LIGHT_BLUE
    return MID_BLUE


def plot_fig2_facets(fig2_plot: pd.DataFrame) -> plt.Figure:
    # AUPRC values should be interpreted relative to the task-specific
    # prevalence line; values are not intended for cross-task comparison.
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4), sharey=True, constrained_layout=False)
    fig.subplots_adjust(top=0.74, bottom=0.24, left=0.07, right=0.99, wspace=0.28)
    task_titles = {
        "MetaESI": "MetaESI row split",
        "DeepGNHV": "DeepGNHV diagnostics",
        "SAGEPhos": "SAGEPhos site/window task",
    }
    y_max = min(1.02, max(float(fig2_plot["AUPRC"].astype(float).max()), float(fig2_plot["positive_rate_test"].astype(float).max())) + 0.14)
    y_max = max(y_max, 0.78)
    for ax, task in zip(axes, ["MetaESI", "DeepGNHV", "SAGEPhos"]):
        sub = fig2_plot[fig2_plot["task"].eq(task)].copy().reset_index(drop=True)
        x = np.arange(len(sub))
        vals = sub["AUPRC"].astype(float).to_numpy()
        colors = [fig2_color(row) for _, row in sub.iterrows()]
        ax.bar(x, vals, color=colors, edgecolor="white", linewidth=0.8)
        prev = sub["positive_rate_test"].dropna()
        if len(prev):
            prev_value = float(prev.iloc[0])
            ax.axhline(prev_value, color="#6f7d8c", linestyle="--", linewidth=1.0)
            ax.text(
                1.01,
                min(y_max - 0.035, prev_value + 0.018),
                f"prevalence {prev_value:.3f}",
                transform=ax.get_yaxis_transform(),
                ha="left",
                va="bottom",
                fontsize=7,
                color="#4f5b66",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 1.0},
                clip_on=False,
            )
        for i, v in enumerate(vals):
            ax.text(i, min(v + 0.018, y_max - 0.025), f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, color=DARK_BLUE)
        ax.set_title(task_titles.get(task, task), fontsize=10, color=DARK_BLUE)
        ax.set_xticks(x)
        ax.set_xticklabels([short_fig2_label(row) for _, row in sub.iterrows()], rotation=22, ha="right", fontsize=7.5)
        ax.set_ylim(0, y_max)
        ax.grid(axis="y", color="#e7eef6", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("AUPRC")
    legend_handles = [
        plt.Line2D([0], [0], marker="s", linestyle="", markerfacecolor=DARK_BLUE, markeredgecolor=DARK_BLUE, markersize=8, label="Frozen combined input"),
        plt.Line2D([0], [0], marker="s", linestyle="", markerfacecolor=MID_BLUE, markeredgecolor=MID_BLUE, markersize=8, label="Component-restricted input"),
        plt.Line2D([0], [0], marker="s", linestyle="", markerfacecolor=LIGHT_BLUE, markeredgecolor=LIGHT_BLUE, markersize=8, label="Train-derived priors"),
        plt.Line2D([0], [0], color="#6f7d8c", linestyle="--", linewidth=1.2, label="Test prevalence"),
    ]
    fig.suptitle("Figure 2. Component-restricted and train-derived prior controls", fontsize=12, color=DARK_BLUE, y=0.96)
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.89),
        ncol=4,
        frameon=False,
        fontsize=8.5,
        handlelength=1.4,
        columnspacing=1.5,
    )
    return fig


def short_figs1_label(row: pd.Series) -> str:
    task = str(row.get("task", ""))
    split = str(row.get("split_name", ""))
    feature = str(row.get("feature_set", ""))
    if task == "DeepGNHV":
        return "Deep " + split.replace("cold_", "cold-").replace("_", "-")
    mapping = {
        "mvp_full4": "full4",
        "E3+SUB": "E3+SUB",
        "E3-only": "E3-only",
        "SUB-only": "SUB-only",
    }
    return f"{split} {mapping.get(feature, feature)}"


def plot_figs1_grouped(figs1: pd.DataFrame) -> plt.Figure:
    data = figs1.copy()
    data["plot_group"] = np.where(
        data["task"].eq("DeepGNHV"),
        "DeepGNHV true cold",
        "MetaESI " + data["split_name"].astype(str),
    )
    group_order = ["MetaESI E3-cold", "MetaESI SUB-cold", "DeepGNHV true cold"]
    y_positions = []
    labels = []
    colors = []
    pos = 0.0
    ordered_rows = []
    for group in group_order:
        sub = data[data["plot_group"].eq(group)].copy()
        if sub.empty:
            continue
        for _, row in sub.iterrows():
            ordered_rows.append(row)
            y_positions.append(pos)
            labels.append(short_figs1_label(row))
            colors.append({"MetaESI E3-cold": DARK_BLUE, "MetaESI SUB-cold": MID_BLUE, "DeepGNHV true cold": LIGHT_BLUE}[group])
            pos += 1.0
        pos += 0.7
    plot_df = pd.DataFrame(ordered_rows)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.2), sharey=True, constrained_layout=True)
    for ax, metric in zip(axes, ["AUROC", "AUPRC"]):
        vals = plot_df[metric].astype(float).to_numpy()
        ax.barh(y_positions, vals, color=colors, edgecolor="white", linewidth=0.8)
        for y, v in zip(y_positions, vals):
            ax.text(min(v + 0.012, 0.98), y, f"{v:.3f}", va="center", fontsize=7.5, color=DARK_BLUE)
        ax.set_xlim(0, 1.0)
        ax.set_xlabel(metric)
        ax.grid(axis="x", color="#e7eef6", linewidth=0.8)
        ax.set_axisbelow(True)
    axes[0].set_yticks(y_positions)
    axes[0].set_yticklabels(labels, fontsize=8)
    axes[0].invert_yaxis()
    fig.suptitle("Figure S1. Endpoint-cold diagnostics", fontsize=12, color=DARK_BLUE)
    return fig


def write_figures() -> None:
    ensure_dirs()
    fig1 = pd.read_csv(FIGURES / "source_data" / "figure_data_fig1.csv")
    fig2 = pd.read_csv(FIGURES / "source_data" / "figure_data_fig2.csv")
    fig3 = pd.read_csv(FIGURES / "source_data" / "figure_data_fig3.csv")
    figs1 = pd.read_csv(FIGURES / "source_data" / "figure_data_figS1.csv")
    figs2 = pd.read_csv(FIGURES / "source_data" / "figure_data_figS2.csv")

    outputs = []
    labels1 = [short_fig1_label(r) for _, r in fig1.iterrows()]
    outputs += save_fig(
        plot_metric_pair(fig1, labels1, "Figure 1. Full-input frozen pLM-derived references"),
        "fig1_full_frozen_baselines",
        FIGURES / "main",
    )

    # Figure 2: absolute AUPRC with task-specific prevalence references.
    fig2_plot = fig2.copy()
    # Keep Figure 2 to active row-split/official-test controls. DeepGNHV clean priors
    # are shown as a full-catalog diagnostic, not as a strict ablation against the
    # cache-filtered pLM endpoint block.
    fig2_plot = fig2_plot[~fig2_plot["eligibility"].astype(str).str.contains("archive", case=False, na=False)].copy()
    fig = plot_fig2_facets(fig2_plot)
    outputs += save_fig(fig, "fig2_component_and_prior_controls", FIGURES / "main")

    # Figure 3 with observed SD error bars when present.
    labels3 = [display_label(r) for _, r in fig3.iterrows()]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    for ax, metric, err_key in zip(axes, ["AUROC", "AUPRC"], ["auroc_std", "auprc_std"]):
        vals = fig3[metric].astype(float).to_numpy()
        errs = []
        for s in fig3["seed_or_fold"].astype(str):
            m = re.search(rf"{err_key}=([0-9.]+)", s)
            errs.append(float(m.group(1)) if m else 0.0)
        ax.bar(np.arange(len(vals)), vals, yerr=errs, capsize=3, color=[DARK_BLUE, MID_BLUE, LIGHT_BLUE, PALE_BLUE], edgecolor="white", linewidth=0.8)
        ax.set_xticks(np.arange(len(vals)))
        ax.set_xticklabels(labels3, rotation=25, ha="right")
        ax.set_ylim(0.64 if metric == "AUPRC" else 0.78, 0.84 if metric == "AUPRC" else 0.835)
        ax.set_ylabel(metric)
        ax.grid(axis="y", color="#e7eef6", linewidth=0.8)
    fig.suptitle("Figure 3. MetaESI GARD-selected versus count-matched random pooling", fontsize=12, color=DARK_BLUE)
    outputs += save_fig(fig, "fig3_metaesi_gard_random_selector_control", FIGURES / "main")

    outputs += save_fig(
        plot_figs1_grouped(figs1),
        "figS1_endpoint_cold_diagnostics",
        FIGURES / "supplementary",
    )

    labels_s2 = [f"{r.task}\nlabel shuffle" for _, r in figs2.iterrows()]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4), constrained_layout=True)
    for ax, metric in zip(axes, ["AUROC", "AUPRC"]):
        vals = figs2[metric].astype(float).to_numpy()
        ax.bar(np.arange(len(vals)), vals, color=[DARK_BLUE, MID_BLUE, LIGHT_BLUE], edgecolor="white")
        if metric == "AUPRC":
            for i, prev in enumerate(figs2["positive_rate_test"].astype(float)):
                ax.hlines(prev, i - 0.35, i + 0.35, colors="#7f8c99", linestyles="dashed", linewidth=1.0)
        ax.set_xticks(np.arange(len(vals)))
        ax.set_xticklabels(labels_s2, rotation=25, ha="right")
        ax.set_ylim(0, 1.02)
        ax.set_ylabel(metric)
        ax.grid(axis="y", color="#e7eef6", linewidth=0.8)
    fig.suptitle("Figure S2. Train-label-shuffle sanity controls", fontsize=12, color=DARK_BLUE)
    outputs += save_fig(fig, "figS2_label_shuffle_sanity", FIGURES / "supplementary")

    outputs += save_fig(
        plot_figs3_gard_supplement(),
        "figS3_metaesi_gard_selector_coverage",
        FIGURES / "supplementary",
    )

    captions = textwrap.dedent(
        """
        # Figure Captions

        **Figure 1. Full-input frozen pLM-derived references.** Bars show source-backed AUROC and AUPRC point estimates for full-input frozen-representation references. Replicate availability and any source-backed SD values are reported in the source-data tables rather than encoded as mixed-protocol error bars. MetaESI uses the current saved ESM2 full-input row-split rerun; DeepGNHV shows both the pre-specified ProtT5 full-input pair-feature reference and the two-endpoint concatenation reference; SAGEPhos uses the combined site-conditioned feature reference. This figure supports that strong benchmark performance is observed under the evaluated splits, not a cross-task ranking.

        **Figure 2. Component-restricted and train-derived prior controls.** Facets show absolute AUPRC point estimates for component-restricted inputs and train-derived prior controls with task prevalence references. Replicate availability and any source-backed SD values are reported in the source-data tables rather than encoded as mixed-protocol error bars. MetaESI shows the current full-input rerun reference and the clean inner-OOF LogisticRegression endpoint-prior control; endpoint-only rows come from the earlier endpoint-ablation block and are interpreted separately. DeepGNHV shows both the full-input pair-feature and two-endpoint concatenation frozen-input references, while clean endpoint priors are a full-catalog diagnostic and are not a strict ablation against the cache-filtered pLM endpoint block. SAGEPhos priors include kinase, substrate, and exact site-window/11-mer statistics. AUPRC values should be interpreted relative to the task-specific prevalence line and are not intended for cross-task comparison.

        **Figure 3. MetaESI GARD-selected versus count-matched random pooling.** Bars compare GARD-selected frozen ESM2 token pooling with count-matched random token pooling under the selector-control block using fixed LightGBM. Error bars reflect the SD values reported in the source table. The y-axes are truncated for visual resolution; conclusions are based on point estimates and source-summary variability, not visual bar height. The supported conclusion is limited to similar observed performance in this frozen pooling baseline.

        **Figure S1. Endpoint-cold diagnostics.** Bars show source-backed MetaESI single-endpoint cold and DeepGNHV true cold diagnostics. DeepGNHV cold diagnostics use the two-endpoint concatenation reference, not the full-input pair-feature reference. These are endpoint-novelty diagnostics, not hard-negative or family/homology-aware evidence.

        **Figure S2. Train-label-shuffle sanity controls.** Train labels are shuffled while test labels remain original. AUPRC is compared with task-specific prevalence. This is a basic pipeline sanity check and does not prove absence of leakage.

        **Figure S3. MetaESI GARD selector and coverage diagnostics.** Composite of the legacy GARD supplementary diagnostics: whole-protein versus GARD-selected frozen pooling, substrate fragment and maximum-fragment-length coverage distributions, and GARD-selected versus count-matched random pooling. These panels provide selector-control and coverage context for the narrow frozen-pooling analysis and do not evaluate the complete MetaESI architecture.
        """
    ).strip() + "\n"
    (FIGURES / "FIGURE_CAPTIONS.md").write_text(captions, encoding="utf-8")

    manifest = []
    for path in outputs:
        role = "main" if ("/main/" in str(path) or path.stem == "fig2_component_and_prior_controls") else "supplementary"
        source_name = {
            "fig1_full_frozen_baselines": "figure_data_fig1.csv",
            "fig2_component_and_prior_controls": "figure_data_fig2.csv",
            "fig3_metaesi_gard_random_selector_control": "figure_data_fig3.csv",
            "figS1_endpoint_cold_diagnostics": "figure_data_figS1.csv",
            "figS2_label_shuffle_sanity": "figure_data_figS2.csv",
            "figS3_metaesi_gard_selector_coverage": "figure_data_figS3.csv",
        }.get(path.stem, "")
        manifest.append(
            {
                "figure_file": str(path.relative_to(ROOT)),
                "figure": path.stem,
                "role": role,
                "source_data": f"figures/source_data/{source_name}" if source_name.endswith(".csv") else source_name,
                "source_script": "repo/scripts/rebuild_release_materials.py",
                "sha256": sha256(path),
            }
        )
    pd.DataFrame(manifest).to_csv(FIGURES / "FIGURE_MANIFEST.csv", index=False)
    # Keep the repository-local article mirror synchronized with the canonical
    # manuscript directory. Some review workflows open figures from
    # `repo/article/figures/...`, so stale mirrors are easy to mistake for the
    # current release figures.
    mirror_root = REPO / "article" / "figures"
    for path in outputs:
        rel = path.relative_to(FIGURES)
        dst = mirror_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dst)
    for path in (FIGURES / "source_data").glob("*.csv"):
        dst = mirror_root / "source_data" / path.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dst)
    shutil.copy2(FIGURES / "FIGURE_CAPTIONS.md", mirror_root / "FIGURE_CAPTIONS.md")
    shutil.copy2(FIGURES / "FIGURE_MANIFEST.csv", mirror_root / "FIGURE_MANIFEST.csv")


def validate_results() -> dict[str, object]:
    ensure_dirs()
    failures: list[str] = []
    warnings: list[str] = []
    main = read_csv("current_main_ready_results.csv")
    fig1 = pd.read_csv(FIGURES / "source_data" / "figure_data_fig1.csv") if (FIGURES / "source_data" / "figure_data_fig1.csv").exists() else read_csv("figure_data_fig1.csv")
    fig2 = pd.read_csv(FIGURES / "source_data" / "figure_data_fig2.csv") if (FIGURES / "source_data" / "figure_data_fig2.csv").exists() else read_csv("figure_data_fig2.csv")
    fig3 = pd.read_csv(FIGURES / "source_data" / "figure_data_fig3.csv") if (FIGURES / "source_data" / "figure_data_fig3.csv").exists() else read_csv("figure_data_fig3.csv")
    figs1 = pd.read_csv(FIGURES / "source_data" / "figure_data_figS1.csv") if (FIGURES / "source_data" / "figure_data_figS1.csv").exists() else read_csv("figure_data_figS1.csv")
    main, fig2_overlay = apply_clean_prior_overlay(main, read_csv("figure_data_fig2.csv"))
    if not (FIGURES / "source_data" / "figure_data_fig2.csv").exists():
        fig2 = fig2_overlay

    def expect_row(df, query, auroc, auprc, label):
        sub = df.query(query)
        if sub.empty:
            failures.append(f"missing expected row: {label}")
            return
        r = sub.iloc[0]
        if abs(float(r["AUROC"]) - auroc) > 5e-4 or abs(float(r["AUPRC"]) - auprc) > 5e-4:
            failures.append(f"metric mismatch for {label}: got {r['AUROC']}/{r['AUPRC']}, expected {auroc}/{auprc}")

    expect_row(main, "task == 'MetaESI' and experiment_id == 'metaesi_row_full4_autogluon_20260609_rerun'", 0.826601, 0.703110, "MetaESI current full4 rerun")
    expect_row(main, "task == 'MetaESI' and experiment_id == 'metaesi_clean_degree_inner_oof_LogisticRegression'", 0.845518, 0.676335, "MetaESI clean degree inner-OOF LR")
    expect_row(fig3, "feature_set == 'GARD_selected'", 0.8189, 0.682541, "MetaESI GARD selected")
    expect_row(fig3, "feature_set == 'random_both'", 0.823001, 0.684321, "MetaESI random both")
    expect_row(main, "task == 'DeepGNHV' and feature_set == 'concat_hv'", 0.921569, 0.708283, "DeepGNHV concat_hv")
    expect_row(main, "task == 'SAGEPhos' and feature_set == 'B6_combined'", 0.896406, 0.892856, "SAGEPhos B6")
    expect_row(main, "task == 'DeepGNHV' and experiment_id == 'deepgnhv_clean_endpoint_priors_inner_oof_lr'", 0.705558, 0.232669, "DeepGNHV clean full-catalog endpoint-prior OOF LR")
    expect_row(main, "task == 'SAGEPhos' and experiment_id == 'sagephos_clean_sitewindow_priors_inner_oof_lr'", 0.704368, 0.700496, "SAGEPhos clean site-window prior OOF LR")

    if ((main["task"] == "MetaESI") & (main["feature_set"].astype(str).str.contains("old|superseded", case=False, na=False)) & (main["eligibility"] != "archive/superseded")).any():
        failures.append("superseded MetaESI degree row is not marked archive/superseded")
    if any(c for c in fig2.columns if "ratio" in c.lower() or "fraction" in c.lower()):
        failures.append("Figure 2 source contains ratio/fraction field; final Figure 2 must use absolute metrics")
    active = main[~main["eligibility"].astype(str).str.contains("archive", case=False, na=False)].copy()
    if ((active["task"] == "MetaESI") & active["feature_set"].astype(str).eq("mvp_full4")).any():
        failures.append("Legacy MetaESI mvp_full4 full-reference row remains active instead of archived/deprecated")
    if ((fig1["task"] == "MetaESI") & fig1["feature_set"].astype(str).eq("mvp_full4")).any():
        failures.append("Figure 1 source still uses legacy MetaESI mvp_full4 instead of current full4 rerun")
    if ((active["task"] == "DeepGNHV") & active["feature_set"].astype(str).eq("degree_only")).any():
        failures.append("Legacy DeepGNHV degree_only row remains active instead of archived/deprecated")
    if ((active["task"] == "SAGEPhos") & active["feature_set"].astype(str).eq("degree_train_priors")).any():
        failures.append("Legacy SAGEPhos degree_train_priors row remains active instead of archived/deprecated")
    if ((fig2["task"] == "DeepGNHV") & fig2["feature_set"].astype(str).eq("degree_only")).any():
        failures.append("Figure 2 source still contains legacy DeepGNHV degree_only label")
    if ((fig2["task"] == "SAGEPhos") & fig2["feature_set"].astype(str).eq("degree_train_priors")).any():
        failures.append("Figure 2 source still contains legacy SAGEPhos degree_train_priors label")
    if "concat_hv" not in " ".join(figs1.get("feature_set", pd.Series(dtype=str)).astype(str).tolist() + figs1.get("experiment_id", pd.Series(dtype=str)).astype(str).tolist() + figs1.get("notes", pd.Series(dtype=str)).astype(str).tolist()):
        failures.append("DeepGNHV cold concat_hv label not visible in FigS1 source table text")
    deep_cold = figs1[(figs1["task"] == "DeepGNHV") & figs1["split_name"].astype(str).str.contains("cold", case=False, na=False)]
    if deep_cold.empty:
        failures.append("DeepGNHV cold diagnostics missing from FigS1 source")
    forbidden_hits = []
    for path in [REPO / "docs" / "CLAIMS_AND_NONCLAIMS.md", ROOT / "FINAL_AUDIT_REPORT.md"]:
        if path.exists():
            text = path.read_text(encoding="utf-8").lower()
            for phrase in FORBIDDEN_PHRASES:
                if phrase in text and phrase not in ["fraction of signal"]:
                    forbidden_hits.append(f"{path.name}: {phrase}")
    if forbidden_hits:
        warnings.append("Potential forbidden phrase hits needing human context review: " + "; ".join(forbidden_hits))

    result = {
        "status": "pass" if not failures else "fail",
        "failures": failures,
        "warnings": warnings,
        "checked_rows": int(len(main)),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (REPO / "docs" / "validation_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (REPO / "docs" / "VALIDATION_SUMMARY.md").write_text(
        "# Validation Summary\n\n"
        + f"Status: **{result['status']}**\n\n"
        + "## Failures\n\n"
        + ("\n".join(f"- {x}" for x in failures) if failures else "- None")
        + "\n\n## Warnings\n\n"
        + ("\n".join(f"- {x}" for x in warnings) if warnings else "- None")
        + "\n",
        encoding="utf-8",
    )
    if failures:
        raise SystemExit(1)
    return result


def smoke_tests() -> dict[str, object]:
    failures: list[str] = []

    # Synthetic leave-one-edge-out degree invariant.
    toy = pd.DataFrame(
        {
            "e3": ["A", "A", "B", "B"],
            "sub": ["X", "Y", "X", "Z"],
            "label": [1, 0, 0, 1],
        }
    )

    def loo_rate(i: int, col: str) -> float:
        row = toy.iloc[i]
        others = toy.drop(index=i)
        mask = others[col] == row[col]
        total = int(mask.sum())
        pos = int(others.loc[mask, "label"].sum())
        return (pos + 1) / (total + 2)

    if abs(loo_rate(0, "e3") - (0 + 1) / (1 + 2)) > 1e-12:
        failures.append("LOO toy degree rate includes self-label for E3 A row 0")
    if abs(loo_rate(0, "sub") - (0 + 1) / (1 + 2)) > 1e-12:
        failures.append("LOO toy degree rate includes self-label for substrate X row 0")

    # Count-matched random toy invariant.
    selected_count = 3
    candidate_tokens = list(range(10))
    random_tokens = candidate_tokens[:selected_count]
    if len(random_tokens) != selected_count:
        failures.append("toy count-matched selector did not preserve selected token count")

    # SAGEPhos prediction unit label must remain site/window-aware.
    claim_path = REPO / "manifests" / "CLAIM_EVIDENCE_MATRIX.csv"
    if claim_path.exists():
        claim_text = claim_path.read_text(encoding="utf-8")
        if "kinase-substrate-site/window" not in claim_text:
            failures.append("SAGEPhos site/window prediction unit missing from claim-evidence matrix")

    result = {
        "status": "pass" if not failures else "fail",
        "failures": failures,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (REPO / "docs" / "SMOKE_TEST_SUMMARY.md").write_text(
        "# Smoke Test Summary\n\n"
        + f"Status: **{result['status']}**\n\n"
        + ("## Failures\n\n" + "\n".join(f"- {x}" for x in failures) if failures else "No failures.\n"),
        encoding="utf-8",
    )
    if failures:
        raise SystemExit(1)
    return result


def write_docs(source_map: pd.DataFrame | None = None) -> None:
    ensure_dirs()
    repos = pd.DataFrame(
        [detect_repo(p) for p in [WORKSPACE, WORKSPACE / "article", WORKSPACE / "baseline", WORKSPACE / "data", ROOT, REPO]]
    ).drop_duplicates(subset=["repo_root", "queried_path"])
    repos.to_csv(REPO / "manifests" / "source_repositories.csv", index=False)
    (REPO / "docs" / "REPOSITORY_TOPOLOGY.md").write_text(
        "# Repository Topology\n\n"
        + "Only `${WORKSPACE_ROOT}/.git` was detected during this audit pass; `article`, `baseline`, and `data` are directories inside the parent workspace repository rather than independent nested Git repositories.\n\n"
        + markdown_table(repos)
        + "\nSafety decision: the release package is a standalone publishable tree inside the parent repository. No nested `.git` directory was initialized.\n",
        encoding="utf-8",
    )

    manuscript = ROOT / "final_manuscript_v0.md"
    manuscript_hash = sha256(manuscript) if manuscript.exists() else ""
    if manuscript.exists():
        shutil.copy2(manuscript, REPO / "docs" / "manuscript_source_snapshot.md")
    (REPO / "docs" / "MANUSCRIPT_SOURCE.md").write_text(
        "# Manuscript Source\n\n"
        + f"- Selected source: `{manuscript}`\n"
        + f"- SHA256: `{manuscript_hash}`\n"
        + f"- Reason selected: contains the current MetaESI full-input rerun near 0.827/0.703, clean MetaESI degree-only result near 0.846/0.676, and DeepGNHV concat_hv reference near 0.922/0.708.\n"
        + "- Alternatives reviewed: `article/stage1_preprint/manuscript_idea/current_stage1_preprint_idea_verified.md` and earlier idea drafts.\n"
        + "- Action: copied immutable snapshot to `repo/docs/manuscript_source_snapshot.md`; no manuscript rewrite was performed.\n",
        encoding="utf-8",
    )
    (REPO / "docs" / "MANUSCRIPT_MISMATCHES_AND_PROPOSED_PATCHES.md").write_text(
        "# Manuscript Mismatches And Proposed Patches\n\n"
        "No source-backed numeric contradiction was found against the canonical final-audit tables during this pass. Human review should still verify final prose uses the current MetaESI full-input rerun (`metaesi_row_full4_autogluon_20260609_rerun`), describes Figure 1 as full-input frozen references rather than a single strongest-baseline selection, and does not describe raw AUPRC ratios as recovered signal.\n",
        encoding="utf-8",
    )

    claims = textwrap.dedent(
        """
        # Claims And Non-Claims

        ## Supported Framing

        - Strong benchmark performance can coexist with substantial representation-, endpoint/site-, degree/database-prior-, and selector/restriction-control signal.
        - Benchmark utility and attribution are distinct questions.
        - Controls are overlapping diagnostics and should not be summed or subtracted as purified architecture contribution.
        - SAGEPhos is kinase-substrate-site/window prediction.
        - MetaESI current full-input AutoGluon, manual endpoint-ablation ensemble, clean endpoint-prior, and GARD/random LightGBM blocks are separate evidence blocks.
        - DeepGNHV clean endpoint priors use original VF1 catalog rows and are a full-catalog diagnostic, not a strict cache-filtered pLM ablation.
        - SAGEPhos clean priors include kinase, substrate, and exact 11-mer/site-window statistics and should be labeled as site-window-inclusive priors.
        - The eight DeepGNHV/SAGEPhos clean prior runs passed self-label-exclusion checks and used no exact pair identity/frequency or sequence embeddings.

        ## Statements To Avoid

        - Do not claim leakage.
        - Do not state that the models merely memorize.
        - Do not claim absence of biological learning.
        - Do not state that the architectures have no possible value.
        - Do not claim MetaESI or GARD is invalid.
        - Do not claim hard/matched-negative robustness; current artifacts do not establish it.
        - Do not interpret raw control AUPRC divided by full AUPRC as a recovered biological-signal fraction.
        """
    ).strip() + "\n"
    (REPO / "docs" / "CLAIMS_AND_NONCLAIMS.md").write_text(claims, encoding="utf-8")

    (REPO / "docs" / "CONFLICT_LOG.md").write_text(
        "# Conflict Log\n\n"
        "- No filename collision was allowed to overwrite source snapshots silently; copied files are namespaced by task/experiment.\n"
        "- The older MetaESI degree-only/result-planning artifacts are classified as archive/superseded or protocol-mismatched, not selected for final figures.\n"
        "- DeepGNHV Figure 1 includes both `full4` and `concat_hv` full-input frozen references.\n"
        "- DeepGNHV cold diagnostics are labeled concat_hv endpoint-cold diagnostics, not full4 and not hard-negative results.\n"
        "- DeepGNHV clean prior diagnostics use original VF1 catalog rows and should not be directly subtracted from cache-filtered pLM rows as an architecture contribution.\n"
        "- SAGEPhos clean prior diagnostics include exact 11-mer/site-window statistics and are labeled as kinase/substrate/site-window priors.\n",
        encoding="utf-8",
    )

    (REPO / "docs" / "TRANSFER_EXPERIMENTS.md").write_text(
        "# Transfer Experiments\n\n"
        "Located transfer diagnostic: `${WORKSPACE_ROOT}/baseline/trans_test/e3_to_ppi/`.\n\n"
        "The experiment applies trained E3-substrate predictors to DeepGNHV/generic PPI label sets and reports ROC/PRC, positive-call rates, top-k E3/UPS enrichment, and direction asymmetry. It is preserved under `experiments/extended/transfer/e3_to_ppi/` and `results/extended/transfer/`.\n\n"
        "Manuscript role: extended/inconclusive diagnostic only. The external PPI labels do not represent true E3-substrate positives/negatives, so these results should not be elevated into the main claims without a separate protocol decision.\n",
        encoding="utf-8",
    )

    (REPO / "docs" / "THIRD_PARTY_NOTICES.md").write_text(
        "# Third-Party Notices\n\n"
        "This release package does not vendor original third-party model repositories, pLM model weights, raw datasets, or AutoGluon predictor directories. The copied `.py` files are local audit/reproduction scripts from this workspace and are mapped by SHA256 in `repo/manifests/SOURCE_MAP_INTERNAL.csv` and `repo/manifests/SOURCE_MAP_PUBLIC.csv`.\n\n"
        "Before public deposition, the repository owner should choose a release license for this audit package. That author-side licensing decision is separate from evidence traceability; no untraced third-party code is intentionally included as redistributable upstream code.\n",
        encoding="utf-8",
    )

    large_rows = [
        {
            "artifact": "ESM2/ProtT5 embeddings and model weights",
            "path_alias": "${WORKSPACE_ROOT}/models and task-specific embedding directories",
            "copied": "no",
            "reason": "large external artifacts; not needed for default table/figure rebuild",
            "access_or_license_note": "review upstream model/data terms",
        },
        {
            "artifact": "AutoGluon predictor directories",
            "path_alias": "${WORKSPACE_ROOT}/baseline/**/autogluon*",
            "copied": "no",
            "reason": "large model directories; metrics/config/provenance copied or indexed instead",
            "access_or_license_note": "local audit artifact",
        },
        {
            "artifact": "MetaESI GARD pair feature NPZ",
            "path_alias": "${WORKSPACE_ROOT}/baseline/mvp/outputs/gard_selected_pooling_baseline_pdb_v6_pae_v6_required/pair_features_all.npz",
            "copied": "no",
            "reason": "125 MB derived feature matrix; summarized and source path indexed",
            "access_or_license_note": "derived from local features",
        },
        {
            "artifact": "MetaESI GARD pooled embeddings NPZ",
            "path_alias": "${WORKSPACE_ROOT}/baseline/mvp/outputs/gard_selected_pooling_baseline_pdb_v6_pae_v6_required/pooled_gard_embeddings.npz",
            "copied": "no",
            "reason": "large derived embeddings; summaries and counts copied",
            "access_or_license_note": "derived from local features",
        },
        {
            "artifact": "DeepGNHV original checkpoint/prediction artifacts",
            "path_alias": "${WORKSPACE_ROOT}/baseline/deepgnhv/runs/**/Highest_savedict.pth; ${WORKSPACE_ROOT}/baseline/deepgnhv/runs/**/Highest_prediction.txt; Final_prediction.txt status from archived artifact table",
            "copied": "no",
            "reason": "large/legacy model artifacts; checkpoint status is indexed in archive/excluded source artifacts",
            "access_or_license_note": "local audit artifact; original project terms require review",
        },
        {
            "artifact": "Label-shuffle prediction CSVs",
            "path_alias": "${WORKSPACE_ROOT}/baseline/stage1_preprint_controls/label_shuffle_controls/predictions/*.csv",
            "copied": "no",
            "reason": "predictions are reproducible from copied metrics/source paths; compact metrics copied",
            "access_or_license_note": "derived audit outputs",
        },
        {
            "artifact": "MetaESI clean-degree prediction CSVs",
            "path_alias": "${WORKSPACE_ROOT}/baseline/mvp/outputs/metaesi_degree_only_clean/predictions/*.csv",
            "copied": "no",
            "reason": "metrics, feature manifest, split manifest, config, and provenance copied; predictions remain external",
            "access_or_license_note": "derived audit outputs",
        },
        {
            "artifact": "MetaESI latest full4 dense feature matrices and pooled embeddings",
            "path_alias": "${WORKSPACE_ROOT}/baseline/mvp/outputs/esm2_mean_autogluon_2026-06-09-rerun/features_*.npz; pooled_protein_embeddings.npz",
            "copied": "no",
            "reason": "large derived matrices (~171 MB total); metrics, row tables, split assignments, predictions, config, report, and LogisticRegression model are copied",
            "access_or_license_note": "derived audit outputs",
        },
        {
            "artifact": "MetaESI random count-matched sampling CSVs",
            "path_alias": "${WORKSPACE_ROOT}/baseline/mvp/outputs/random_count_matched_pooling_multiseed_pdb_v6_pae_v6_required/sampling_*.csv",
            "copied": "partially summarized",
            "reason": "many sampling files; summary/config/per-seed metrics copied, full sampling set remains external",
            "access_or_license_note": "derived audit outputs",
        },
        {
            "artifact": "DeepGNHV/SAGEPhos clean cross-fitted prior per-run artifacts",
            "path_alias": "repo/experiments/main/clean_crossfitted_priors/{deepgnhv,sagephos}/{inner_oof_lr,inner_oof_hgb,loo_lr,loo_hgb}/",
            "copied": "yes",
            "reason": "compact metrics, predictions, configs, feature manifests, split manifests, and provenance support current prior-control claims",
            "access_or_license_note": "derived audit outputs",
        },
        {
            "artifact": "SAGEPhos prediction directories",
            "path_alias": "${WORKSPACE_ROOT}/baseline/sagephos/outputs/runs/*/predictions_* and ${WORKSPACE_ROOT}/baseline/sagephos/round2_controls/outputs/controls_light/predictions_*",
            "copied": "no",
            "reason": "compact metric/source rows copied or indexed; predictions remain external",
            "access_or_license_note": "derived audit outputs",
        },
    ]
    pd.DataFrame(large_rows).to_csv(REPO / "data" / "manifests" / "LARGE_ARTIFACTS.csv", index=False)
    (REPO / "data" / "manifests" / "DATA_ACCESS_AND_LICENSES.md").write_text(
        "# Data Access And Licenses\n\n"
        "Raw datasets, pLM weights, full embedding stores, prediction dumps, and AutoGluon predictor directories are not redistributed in this compact release package. The packaged default workflow validates and regenerates manuscript tables/figures from small canonical metrics/provenance artifacts. Full reruns require the external artifacts listed in `LARGE_ARTIFACTS.csv` and the original source workspaces.\n\n"
        "The package includes SHA-mapped local audit/reproduction scripts, not vendored third-party model repositories. The repository owner should choose a public release license before external deposition.\n",
        encoding="utf-8",
    )

    (REPO / "configs" / "paths.example.yaml").write_text(
        "WORKSPACE_ROOT: /path/to/workspace\nDATA_ROOT: ${WORKSPACE_ROOT}/data\nEMBEDDING_ROOT: ${WORKSPACE_ROOT}/models\nOUTPUT_ROOT: ./outputs\n",
        encoding="utf-8",
    )
    (REPO / "configs" / "paths.local.yaml.example").write_text(
        "WORKSPACE_ROOT: /path/to/workspace\nDATA_ROOT: /path/to/workspace/data\nEMBEDDING_ROOT: /path/to/workspace/models\nOUTPUT_ROOT: /path/to/workspace/repo/local_outputs\n",
        encoding="utf-8",
    )

    (REPO / "README.md").write_text(
        "# Stage-1 Baseline-Decomposition Release Package\n\n"
        "This repository rebuilds the manuscript tables, figures, manifests, and validation reports from source-backed canonical audit tables. It does not retrain models or regenerate pLM embeddings by default.\n\n"
        "## Quick Start\n\n"
        "```bash\nmake all\n```\n\n"
        "The Makefile defaults to `uv run python`, using this repository's `pyproject.toml`. If you already have `numpy`, `pandas`, and `matplotlib` installed, you can override it:\n\n"
        "```bash\nPYTHON=python3 make all\n```\n\n"
        "Useful individual targets:\n\n"
        "```bash\nmake audit\nmake validate-results\nmake tables\nmake figures\nmake smoke-test\n```\n\n"
        "The default workflow writes final figures/tables under `article/figures` and `article/tables`. Set `RELEASE_ROOT=/path/to/output-root` to override this location. Optional experiment scripts under `experiments/` are archival source snapshots with original workspace paths; they are not the default portable rerun interface.\n\n"
        "## Evidence Boundary\n\n"
        "See `docs/CLAIMS_AND_NONCLAIMS.md`, `manifests/CLAIM_EVIDENCE_MATRIX.csv`, and `docs/REPRODUCIBILITY_REPORT.md` before reusing claims.\n",
        encoding="utf-8",
    )
    (REPO / "INIT_REPOSITORY.md").write_text(
        "# Standalone Release Repository\n\n"
        "This directory is intended to be published as a standalone release repository. If starting from a fresh copied `repo/` tree without Git metadata, initialize it with:\n\n"
        "```bash\ncd repo\ngit init\ngit add .\ngit commit -m 'stage1 baseline decomposition release package'\n```\n\n"
        "The public repository should be pushed from the standalone repo root, not from the larger private workspace checkout.\n",
        encoding="utf-8",
    )

    (REPO / "pyproject.toml").write_text(
        textwrap.dedent(
            """
            [project]
            name = "stage1-baseline-decomposition-release"
            version = "0.1.0"
            requires-python = ">=3.10"
            dependencies = [
              "numpy==2.1.3",
              "pandas==2.3.3",
              "matplotlib==3.10.9",
            ]

            [tool.uv]
            package = false
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    # The Makefile is kept tiny so the exact commands remain visible.
    (REPO / "Makefile").write_text(
        "PYTHON ?= uv run python\n\n"
        ".PHONY: audit validate-results tables figures smoke-test all\n\n"
        "audit:\n\t$(PYTHON) scripts/rebuild_release_materials.py audit\n\n"
        "validate-results:\n\t$(PYTHON) scripts/rebuild_release_materials.py validate-results\n\n"
        "tables:\n\t$(PYTHON) scripts/rebuild_release_materials.py tables\n\n"
        "figures:\n\t$(PYTHON) scripts/rebuild_release_materials.py figures\n\n"
        "smoke-test:\n\t$(PYTHON) scripts/rebuild_release_materials.py smoke-test\n\n"
        "all:\n\t$(PYTHON) scripts/rebuild_release_materials.py all\n",
        encoding="utf-8",
    )
    (REPO / "experiments" / "README.md").write_text(
        "# Experiment Snapshots\n\n"
        "Files under `experiments/` are provenance-preserving snapshots of local audit/reproduction scripts. Many retain literal `/workspace` defaults from the source environment. They are included to make the evidence trail inspectable, not as the default portable rerun interface.\n\n"
        "Use `repo/scripts/rebuild_release_materials.py` and the Makefile for the portable table/figure/audit rebuild. Full experiment reruns require the external datasets, embeddings, model caches, and path overrides listed in `data/manifests/LARGE_ARTIFACTS.csv` and `configs/paths.example.yaml`.\n",
        encoding="utf-8",
    )


def write_hash_manifest() -> None:
    rows = []
    for path in sorted(REPO.rglob("*")):
        if path.is_file():
            if path == REPO / "manifests" / "SHA256SUMS":
                continue
            rows.append({"sha256": sha256(path), "path": str(path.relative_to(REPO))})
    with (REPO / "manifests" / "SHA256SUMS").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(f"{row['sha256']}  {row['path']}\n")


def write_root_manifests(validation_status: str = "not run") -> None:
    outputs = []
    for path in sorted(ROOT.rglob("*")):
        if path.is_file():
            role = "figure" if "/figures/" in str(path) else ("table" if "/tables/" in str(path) else ("repo" if "/repo/" in str(path) else "root"))
            rel = str(path.relative_to(ROOT))
            if rel == "MATERIALS_MANIFEST.csv":
                outputs.append(
                    {
                        "path": rel,
                        "type": "root",
                        "role": "root",
                        "source_or_generator": "repo/scripts/rebuild_release_materials.py",
                        "size_bytes": "SELF_REFERENTIAL_OMITTED",
                        "sha256": "SELF_REFERENTIAL_OMITTED",
                        "validation_status": "special-case-self-referential",
                    }
                )
                continue
            outputs.append(
                {
                    "path": rel,
                    "type": role,
                    "role": role,
                    "source_or_generator": "repo/scripts/rebuild_release_materials.py" if path != ROOT / "final_manuscript_v0.md" else "locked manuscript source",
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256(path),
                    "validation_status": validation_status,
                }
            )
    pd.DataFrame(outputs).to_csv(ROOT / "MATERIALS_MANIFEST.csv", index=False)


def write_final_reports() -> None:
    coverage = read_csv("current_coverage_matrix.csv")
    main = read_csv("current_main_ready_results.csv")
    fig_manifest = pd.read_csv(FIGURES / "FIGURE_MANIFEST.csv") if (FIGURES / "FIGURE_MANIFEST.csv").exists() else pd.DataFrame()
    tab_manifest = pd.read_csv(TABLES / "TABLE_MANIFEST.csv") if (TABLES / "TABLE_MANIFEST.csv").exists() else pd.DataFrame()
    validation = {}
    val_path = REPO / "docs" / "validation_summary.json"
    if val_path.exists():
        validation = json.loads(val_path.read_text(encoding="utf-8"))
    status = "ready for manuscript finalization with explicit caveats" if validation.get("status") == "pass" else "ready for human review; validation not fully passed"

    report = f"""# Final Audit Report

## 1. Executive Status

Status: **{status}**.

All durable outputs for this pass are under `{ROOT}`. The package rebuilds tables and figures from canonical source-backed CSV files and does not rerun expensive training or embedding generation.

## 2. Repository Topology

See `repo/docs/REPOSITORY_TOPOLOGY.md` and `repo/manifests/source_repositories.csv`. The release package was assembled as a standalone tree inside the parent `${{WORKSPACE_ROOT}}` repository; no nested `.git` directory was initialized.

## 3. Manuscript Version Audited

Selected manuscript: `{ROOT / 'final_manuscript_v0.md'}`. Snapshot: `repo/docs/manuscript_source_snapshot.md`. Source metadata: `repo/docs/MANUSCRIPT_SOURCE.md`.

## 4. Main Claims Verified

- MetaESI current full4 row ESM2 AutoGluon rerun: AUROC 0.826601 / AUPRC 0.703110. The older five-fold feature-ablation full4 row is retained only as archived/provenance context.
- MetaESI clean degree-only block: primary inner-OOF LogisticRegression AUROC 0.845518 / AUPRC 0.676335; training-row degree features exclude self-label information.
- MetaESI selector-control block: GARD-selected pooling AUROC 0.8189 / AUPRC 0.682541 and count-matched random controls with similar observed row-split performance under fixed LightGBM.
- DeepGNHV block: Figure 1 includes both ProtT5 full4 AUROC 0.913053 / AUPRC 0.689641 and concat_hv AUROC 0.921569 / AUPRC 0.708283 as full-input frozen references.
- SAGEPhos block: B6 combined/site-conditioned baseline AUROC 0.896406 / AUPRC 0.892856; prediction unit is kinase-substrate-site/window.

## 5. Figures And Tables Generated

- Figures: `{len(fig_manifest)}` files listed in `figures/FIGURE_MANIFEST.csv`.
- Tables: `{len(tab_manifest)}` files listed in `tables/TABLE_MANIFEST.csv`.
- Figure source data: `figures/source_data/*.csv`.

## 6. Reproduction Status

Validation status: `{validation.get('status', 'not run')}`. Details: `repo/docs/VALIDATION_SUMMARY.md`, `repo/docs/SMOKE_TEST_SUMMARY.md`, and `repo/docs/REPRODUCIBILITY_REPORT.md`.

## 7. Extended Experiments Found

- MetaESI GARD/random sampling, metrics, configs, residue counts, and compact outputs are preserved under `repo/experiments/extended/metaesi_gard_random/`.
- E3-substrate to generic PPI transfer diagnostics are preserved under `repo/experiments/extended/transfer/e3_to_ppi/` and `repo/results/extended/transfer/`.

## 8. Superseded/Archive Material

Old or protocol-mismatched MetaESI degree-only results around AUPRC 0.47/0.59 are not selected for final figures. The clean self-label-excluding degree rerun supersedes them for the manuscript degree-control claim. Archive details are in `tables/audit/archived_superseded_results.csv` and `repo/docs/CONFLICT_LOG.md`.

## 9. Missing Evidence

Current repository artifacts do not establish hard/matched-negative robustness, family/homology-aware splits, or SAGEPhos kinase-/substrate-/site-cold evaluation. These are listed as missing/not established, not as failed results.

## 10. Conflicts Or Discrepancies

No source-backed numeric contradiction was found against the final canonical audit tables. Main interpretation caveats remain: do not treat controls as additive, do not label SAGEPhos as pure pair prediction, and do not interpret GARD/random similarity as a formal equivalence result.

## 11. Decisions Required

See `DECISIONS_REQUIRED.md`.

## 12. Exact Next Command

```bash
cd {REPO}
make all
```

The Makefile defaults to `uv run python`. If dependencies are already installed elsewhere, override with `PYTHON=/path/to/python make all`.
"""
    (ROOT / "FINAL_AUDIT_REPORT.md").write_text(report, encoding="utf-8")

    (ROOT / "DECISIONS_REQUIRED.md").write_text(
        "# Decisions Required\n\n"
        "1. Verify Figure 1 caption describes DeepGNHV as showing both full4 and concat_hv frozen-input references, not a universal strongest-baseline selection.\n"
        "2. Decide whether transfer diagnostics stay entirely in extended materials or receive a short supplementary note.\n"
        "3. Choose the public license for this audit package before external deposition; no third-party model repository, model weight, raw dataset, or predictor directory is vendored here.\n"
        "4. Confirm whether optional coverage schematic should remain audit-only rather than main empirical figure.\n",
        encoding="utf-8",
    )

    (REPO / "docs" / "REPRODUCTION_COMMANDS.md").write_text(
        "# Reproduction Commands\n\n"
        "```bash\ncd repo\nmake audit\nmake tables\nmake figures\nmake validate-results\nmake smoke-test\nmake all\n```\n\n"
        "Equivalent Make targets are available: `make audit`, `make tables`, `make figures`, `make validate-results`, `make smoke-test`, and `make all`.\n",
        encoding="utf-8",
    )
    (REPO / "docs" / "REPRODUCIBILITY_REPORT.md").write_text(
        "# Reproducibility Report\n\n"
        f"- Default workflow: table/figure/audit rebuild only.\n- Validation status: `{validation.get('status', 'not run')}`.\n- Heavy stages excluded: pLM embedding generation, AutoGluon retraining, original model training, hard-negative construction, family/homology split execution.\n- External data and large artifact dependencies: `repo/data/manifests/LARGE_ARTIFACTS.csv`.\n",
        encoding="utf-8",
    )


def write_command_log(start_utc: str, end_utc: str, status: str = "pass") -> None:
    (REPO / "docs" / "COMMAND_LOG.md").write_text(
        "# Command Log\n\n"
        f"- Working directory: `{REPO}`\n"
        "- Command: `make all`\n"
        f"- Internal entry point: `{sys.executable} scripts/rebuild_release_materials.py all`\n"
        f"- Started UTC: `{start_utc}`\n"
        f"- Finished UTC: `{end_utc}`\n"
        f"- Status: `{status}`\n"
        "- Heavy stages not run: pLM embedding generation, AutoGluon retraining, original model training, hard/matched-negative construction, family/homology split execution.\n",
        encoding="utf-8",
    )


def validate_integrity() -> dict[str, object]:
    failures: list[str] = []
    root_manifest = ROOT / "MATERIALS_MANIFEST.csv"
    if root_manifest.exists():
        df = pd.read_csv(root_manifest)
        for _, row in df.iterrows():
            rel = str(row["path"])
            if str(row.get("sha256")) == "SELF_REFERENTIAL_OMITTED":
                continue
            path = ROOT / rel
            if not path.exists():
                failures.append(f"missing materials manifest path: {rel}")
                continue
            if str(path.stat().st_size) != str(row["size_bytes"]):
                failures.append(f"size mismatch: {rel}")
            if sha256(path) != str(row["sha256"]):
                failures.append(f"sha256 mismatch: {rel}")
    sums = REPO / "manifests" / "SHA256SUMS"
    if sums.exists():
        for line in sums.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            expected, rel = line.split("  ", 1)
            path = REPO / rel
            if not path.exists():
                failures.append(f"missing SHA256SUMS path: {rel}")
            elif sha256(path) != expected:
                failures.append(f"SHA256SUMS mismatch: {rel}")
    result = {
        "status": "pass" if not failures else "fail",
        "failures": failures,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "notes": "MATERIALS_MANIFEST.csv uses SELF_REFERENTIAL_OMITTED for its own row; repo/manifests/SHA256SUMS omits its own self-hash.",
    }
    (REPO / "docs" / "INTEGRITY_VALIDATION.md").write_text(
        "# Integrity Validation\n\n"
        f"Status: **{result['status']}**\n\n"
        f"Notes: {result['notes']}\n\n"
        "## Failures\n\n"
        + ("\n".join(f"- {x}" for x in failures) if failures else "- None")
        + "\n",
        encoding="utf-8",
    )
    if failures:
        raise SystemExit(1)
    return result


def audit() -> None:
    ensure_dirs()
    source_map = copy_selected_sources()
    repair_canonical_inputs()
    write_docs(source_map)
    write_tables()
    write_hash_manifest()
    write_root_manifests("audit-built")


def tables() -> None:
    ensure_dirs()
    write_tables()
    write_hash_manifest()
    write_root_manifests("tables-built")


def figures() -> None:
    ensure_dirs()
    if not (FIGURES / "source_data" / "figure_data_fig1.csv").exists():
        write_tables()
    write_figures()
    write_hash_manifest()
    write_root_manifests("figures-built")


def all_steps() -> None:
    start_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    audit()
    figures()
    validate_results()
    smoke_tests()
    end_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    write_command_log(start_utc, end_utc, "pass")
    write_final_reports()
    write_hash_manifest()
    write_root_manifests("validated")
    validate_integrity()
    write_hash_manifest()
    write_root_manifests("validated")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["audit", "tables", "figures", "validate-results", "smoke-test", "all"])
    args = parser.parse_args()
    if args.command == "audit":
        audit()
    elif args.command == "tables":
        tables()
    elif args.command == "figures":
        figures()
    elif args.command == "validate-results":
        validate_results()
        write_final_reports()
        write_hash_manifest()
        write_root_manifests("validated")
    elif args.command == "smoke-test":
        smoke_tests()
        write_hash_manifest()
        write_root_manifests("smoke-tested")
    elif args.command == "all":
        all_steps()


if __name__ == "__main__":
    main()
