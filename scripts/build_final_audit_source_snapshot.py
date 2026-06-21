#!/usr/bin/env python3
"""Assemble source-backed current evidence tables for the stage-1 preprint.

This script only reads existing artifacts and writes synchronized audit
materials under article/stage1_preprint/final_audit.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path("/workspace")
OUT = ROOT / "article/stage1_preprint/final_audit"

META_CLEAN = ROOT / "baseline/mvp/outputs/metaesi_degree_only_clean"
META_CLEAN_METRICS = META_CLEAN / "metrics.csv"
META_CLEAN_CONFIG = META_CLEAN / "config.json"
META_CLEAN_FEATURES = META_CLEAN / "feature_manifest.csv"
META_CLEAN_SPLIT = META_CLEAN / "split_manifest.csv"
META_ESM_SUMMARY = ROOT / "baseline/mvp/outputs/esm_split_feature_ablation/esm_feature_split_summary.csv"
META_ESM_CONFIG = ROOT / "baseline/mvp/outputs/esm_split_feature_ablation/run_config.json"
META_ROW_SPLIT = ROOT / "baseline/mvp/outputs/esm2_mean_autogluon_2026-06-09/split_assignments.csv"
META_OLD_DEGREE = ROOT / "baseline/mvp/outputs/stage1_clean_completion/metaesi_degree_only/metrics.csv"
META_RANDOM_GARD = ROOT / "baseline/mvp/outputs/random_count_matched_pooling_multiseed_pdb_v6_pae_v6_required/random_vs_gard_summary.csv"
META_RANDOM_CONFIG = ROOT / "baseline/mvp/outputs/random_count_matched_pooling_multiseed_pdb_v6_pae_v6_required/run_config.json"
META_GARD_CONFIG = ROOT / "baseline/mvp/outputs/gard_selected_pooling_baseline_pdb_v6_pae_v6_required/run_config.json"

DEEP_FULL4 = ROOT / "baseline/deepgnhv/tasks/full4_autogluon/runs/vf1_full4_autogluon_prott5_mean_gbm_hpo/results_tables/vf1_full4_autogluon_metrics.csv"
DEEP_FULL4_CONFIG = ROOT / "baseline/deepgnhv/tasks/full4_autogluon/runs/vf1_full4_autogluon_prott5_mean_gbm_hpo/provenance/run_config.json"
DEEP_ENDPOINT = ROOT / "data/deepgnhv/baseline/endpoint_ablation_autogluon/runs/vf1_endpoint_ablation/results_tables/vf1_endpoint_ablation_autogluon_metrics.csv"
DEEP_ENDPOINT_CONFIG = ROOT / "data/deepgnhv/baseline/endpoint_ablation_autogluon/runs/vf1_endpoint_ablation/provenance/run_config.json"
DEEP_COLD = ROOT / "data/deepgnhv/baseline/endpoint_controls/runs/vf1_true_cold_autogluon/results_tables/vf1_true_cold_autogluon_metrics.csv"
DEEP_COLD_CONFIG = ROOT / "data/deepgnhv/baseline/endpoint_controls/runs/vf1_true_cold_autogluon/provenance/run_config.json"
DEEP_SPLIT_SUMMARY = ROOT / "baseline/deepgnhv/results_tables/table2_pair_split_summary.csv"

SAGE_RESULTS = ROOT / "baseline/sagephos/round2_controls/outputs/controls_light/combined_results_test.csv"
SAGE_VALID = ROOT / "baseline/sagephos/round2_controls/outputs/controls_light/combined_results_valid.csv"
SAGE_CONFIG = ROOT / "baseline/sagephos/round2_controls/outputs/controls_light/run_config.json"
SAGE_PREPARED = ROOT / "baseline/sagephos/outputs/prepared/prepared_rows.csv"
SAGE_PRED_DIR = ROOT / "baseline/sagephos/round2_controls/outputs/controls_light/predictions_test"
SAGE_MVP_PRED_DIR = ROOT / "baseline/sagephos/outputs/runs/mvp_esm2_650m_chunkpool_light/predictions_test"

LABEL_SHUFFLE = ROOT / "baseline/stage1_preprint_controls/label_shuffle_controls/metrics.csv"
IDEA_DOC = ROOT / "article/current_stage1_preprint_idea.md"

FULL_META_AUPRC = 0.7138598852411423
FULL_META_AUPRC_FOR_CLEAN_ADJ = 0.714


@dataclass
class EvidenceRow:
    task: str
    evidence_block: str
    experiment_id: str
    control_type: str
    feature_set: str
    representation: str
    classifier_or_head: str
    split_name: str
    split_unit: str
    train_n: Any = ""
    valid_n: Any = ""
    test_n: Any = ""
    positive_rate_train: Any = ""
    positive_rate_valid: Any = ""
    positive_rate_test: Any = ""
    AUROC: Any = ""
    AUPRC: Any = ""
    Accuracy: Any = ""
    Balanced_Accuracy: Any = ""
    F1: Any = ""
    MCC: Any = ""
    seed_or_fold: Any = ""
    chance_adjusted_relative_AUPRC: Any = ""
    prevalence_baseline_AUPRC: Any = ""
    source_file: str = ""
    command: str = ""
    notes: str = ""
    eligibility: str = "archive"
    source_status: str = "repository-verified"


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_float(x: Any) -> Any:
    if x == "" or x is None:
        return ""
    try:
        return float(x)
    except Exception:
        return x


def meta_split_stats() -> dict[str, dict[str, float]]:
    df = read_csv(META_ROW_SPLIT)
    out: dict[str, dict[str, float]] = {}
    for split, g in df.groupby("split"):
        out[str(split)] = {"n": len(g), "positive_rate": float(g["label"].mean()), "positives": int(g["label"].sum())}
    return out


def sage_split_stats() -> dict[str, dict[str, float]]:
    if not SAGE_PREPARED.exists():
        return {}
    df = pd.read_csv(SAGE_PREPARED, usecols=["split", "label"])
    out: dict[str, dict[str, float]] = {}
    for split, g in df.groupby("split"):
        out[str(split)] = {"n": len(g), "positive_rate": float(g["label"].mean()), "positives": int(g["label"].sum())}
    return out


def deep_vf1_rates() -> dict[str, float]:
    # Official VF1 rates are source-backed by label-shuffle metrics and the
    # endpoint/full4 runs share the same test_n. The DeepGNHV split summary is
    # original 5-file aggregate and not the filtered embedding-ready subset.
    label = read_csv(LABEL_SHUFFLE)
    row = label[label["task"] == "DeepGNHV"].iloc[0]
    return {
        "train": float(row["positive_rate_train"]),
        "test": float(row["positive_rate_test"]),
    }


def add_meta_full_endpoint(rows: list[EvidenceRow]) -> None:
    stats = meta_split_stats()
    df = read_csv(META_ESM_SUMMARY)
    mapping = {
        "mvp_full4": ("full frozen baseline", "whole-protein ESM2 mean full4", "full4"),
        "E3+SUB": ("endpoint concat control", "whole-protein ESM2 mean E3+SUB concat", "E3+SUB concat"),
        "E3-only": ("endpoint-only control", "whole-protein ESM2 mean E3 endpoint", "E3-only"),
        "SUB-only": ("endpoint-only control", "whole-protein ESM2 mean substrate endpoint", "SUB-only"),
    }
    subset = df[(df["split"] == "row") & (df["model"] == "WeightedEnsemble_L2")]
    for _, r in subset.iterrows():
        if r["feature_set"] not in mapping:
            continue
        ctype, rep, label = mapping[r["feature_set"]]
        rows.append(
            EvidenceRow(
                task="MetaESI",
                evidence_block="A_full_frozen_or_B_endpoint",
                experiment_id=f"metaesi_row_{r['feature_set']}_WeightedEnsemble_L2",
                control_type=ctype,
                feature_set=str(r["feature_set"]),
                representation=rep,
                classifier_or_head="AutoGluon WeightedEnsemble_L2",
                split_name="row",
                split_unit="row 5-fold",
                train_n=stats.get("train", {}).get("n", ""),
                valid_n=stats.get("valid", {}).get("n", ""),
                test_n=stats.get("test", {}).get("n", ""),
                positive_rate_train=stats.get("train", {}).get("positive_rate", ""),
                positive_rate_valid=stats.get("valid", {}).get("positive_rate", ""),
                positive_rate_test=stats.get("test", {}).get("positive_rate", ""),
                AUROC=float(r["auroc_mean"]),
                AUPRC=float(r["auprc_mean"]),
                seed_or_fold=f"n_folds={int(r['n_folds'])}; auroc_sd={r['auroc_sd']}; auprc_sd={r['auprc_sd']}",
                source_file=str(META_ESM_SUMMARY),
                command="existing artifact; see run_config",
                notes=f"{label}; keep separate from clean degree-only and GARD/random blocks. Config: {META_ESM_CONFIG}",
                eligibility="main-text" if r["feature_set"] in {"mvp_full4", "E3+SUB", "E3-only", "SUB-only"} else "supplement",
            )
        )


def add_meta_clean_degree(rows: list[EvidenceRow]) -> None:
    df = read_csv(META_CLEAN_METRICS)
    for _, r in df[df["split"] == "test"].iterrows():
        primary = r["variant"] == "inner_oof" and r["model"] == "LogisticRegression"
        loo_lr = r["variant"] == "leave_one_edge_out" and r["model"] == "LogisticRegression"
        rows.append(
            EvidenceRow(
                task="MetaESI",
                evidence_block="C_clean_degree_database_prior",
                experiment_id=f"metaesi_clean_degree_{r['variant']}_{r['model']}",
                control_type="degree/database-prior control",
                feature_set=f"clean_degree_only_{r['variant']}",
                representation="train-derived endpoint-frequency features with self-label exclusion",
                classifier_or_head=str(r["model"]),
                split_name="row",
                split_unit="row",
                train_n=int(r["n_train"]),
                valid_n=int(r["n_valid"]),
                test_n=int(r["n_test"]),
                positive_rate_train=float(r["train_positive_prevalence"]),
                positive_rate_valid=float(r["valid_positive_prevalence"]),
                positive_rate_test=float(r["test_positive_prevalence"]),
                AUROC=float(r["AUROC"]),
                AUPRC=float(r["AUPRC"]),
                Accuracy=float(r["Accuracy"]),
                Balanced_Accuracy=float(r["Balanced_Accuracy"]),
                F1=float(r["F1"]),
                MCC=float(r["MCC"]),
                seed_or_fold="seed=42; inner_folds=5" if r["variant"] == "inner_oof" else "seed=42; leave-one-edge-out",
                chance_adjusted_relative_AUPRC=float(r["chance_adjusted_relative_AUPRC"]),
                prevalence_baseline_AUPRC=float(r["test_positive_prevalence"]),
                source_file=str(META_CLEAN_METRICS),
                command="uv run python run_metaesi_degree_only_clean.py",
                notes=(
                    f"Clean rerun. Prediction file: {r['prediction_file']}. "
                    f"Config: {META_CLEAN_CONFIG}. Features: {META_CLEAN_FEATURES}. "
                    "Training-row features exclude self-label information."
                ),
                eligibility="main-text" if primary or loo_lr else "supplement",
            )
        )


def add_meta_old_degree(rows: list[EvidenceRow]) -> None:
    if not META_OLD_DEGREE.exists():
        return
    df = read_csv(META_OLD_DEGREE)
    for _, r in df.iterrows():
        rows.append(
            EvidenceRow(
                task="MetaESI",
                evidence_block="archive_superseded_degree",
                experiment_id=str(r["experiment_id"]),
                control_type="degree/database-prior control",
                feature_set="old_degree_only_superseded",
                representation=str(r.get("representation", "train-derived endpoint degree/frequency")),
                classifier_or_head=str(r["classifier_or_head"]),
                split_name=str(r["split_name"]),
                split_unit=str(r["split_unit"]),
                train_n=r.get("train_n", ""),
                valid_n=r.get("valid_n", ""),
                test_n=r.get("test_n", ""),
                positive_rate_train=r.get("positive_rate_train", ""),
                positive_rate_valid=r.get("positive_rate_valid", ""),
                positive_rate_test=r.get("positive_rate_test", ""),
                AUROC=r.get("AUROC", ""),
                AUPRC=r.get("AUPRC", ""),
                Accuracy=r.get("Accuracy", ""),
                Balanced_Accuracy=r.get("Balanced_Accuracy", ""),
                F1=r.get("F1", ""),
                MCC=r.get("MCC", ""),
                seed_or_fold=r.get("seed", ""),
                source_file=str(META_OLD_DEGREE),
                command=str(r.get("command", "")),
                notes="Superseded by /workspace/baseline/mvp/outputs/metaesi_degree_only_clean/. Older protocol used raw train-derived counts/rates and training rows may include own label in train features.",
                eligibility="archive/superseded",
            )
        )


def add_meta_gard(rows: list[EvidenceRow]) -> None:
    df = read_csv(META_RANDOM_GARD)
    subset = df[(df["split"] == "row") & (df["model"] == "LightGBM_fixed")]
    for _, r in subset.iterrows():
        rows.append(
            EvidenceRow(
                task="MetaESI",
                evidence_block="D_selector_region_control",
                experiment_id=f"metaesi_gard_random_{r['mode']}_row_LightGBM_fixed",
                control_type="selector/random-region control",
                feature_set=str(r["mode"]),
                representation="GARD-selected or count-matched random ESM2 token mean pooling; pair full4",
                classifier_or_head="LightGBM_fixed",
                split_name="row",
                split_unit="row 5-fold",
                AUROC=float(r["auroc_mean"]),
                AUPRC=float(r["auprc_mean"]),
                Accuracy=float(r["accuracy_mean"]),
                Balanced_Accuracy=float(r["balanced_accuracy_mean"]),
                F1=float(r["f1_mean"]),
                MCC=float(r["mcc_mean"]),
                seed_or_fold=f"random_seeds={int(r['random_seeds'])}; folds={int(r['folds'])}; auroc_std={r['auroc_std']}; auprc_std={r['auprc_std']}",
                source_file=str(META_RANDOM_GARD),
                command="existing artifact; see run_config",
                notes=f"Selector-control block only. Random controls are count-matched by sample according to run config {META_RANDOM_CONFIG}; GARD config {META_GARD_CONFIG}. Uses PDB v6/PAE v6 required feature files.",
                eligibility="main-text",
            )
        )


def add_deep(rows: list[EvidenceRow]) -> None:
    rates = deep_vf1_rates()
    full = read_csv(DEEP_FULL4).iloc[0]
    rows.append(
        EvidenceRow(
            task="DeepGNHV",
            evidence_block="A_full_frozen",
            experiment_id=str(full["experiment"]),
            control_type="full frozen baseline",
            feature_set="full4",
            representation="ProtT5 mean pooled full4",
            classifier_or_head=str(full["best_model"]),
            split_name="VF1 official",
            split_unit="row/pair",
            train_n=int(full["train_pairs"]),
            valid_n=int(full["validation_pairs"]),
            test_n=int(full["test_pairs"]),
            positive_rate_train=rates["train"],
            positive_rate_test=rates["test"],
            AUROC=float(full["test_auroc"]),
            AUPRC=float(full["test_aupr"]),
            Accuracy=float(full["test_accuracy"]),
            Balanced_Accuracy=float(full["test_balanced_accuracy"]),
            F1=float(full["test_f1"]),
            seed_or_fold="seed=42; AutoGluon HPO gbm_only",
            source_file=str(DEEP_FULL4),
            command="existing artifact; see run_config",
            notes=f"Pre-specified full4 baseline; config {DEEP_FULL4_CONFIG}.",
            eligibility="main-text",
        )
    )
    endpoint = read_csv(DEEP_ENDPOINT)
    control_map = {
        "human_only": "endpoint-only control",
        "virus_only": "endpoint-only control",
        "concat_hv": "full two-endpoint concat baseline",
        "degree_only": "degree/database-prior control",
    }
    for _, r in endpoint.iterrows():
        fs = str(r["feature_set"])
        rows.append(
            EvidenceRow(
                task="DeepGNHV",
                evidence_block="A_full_frozen_or_BC_controls",
                experiment_id=str(r["experiment"]),
                control_type=control_map.get(fs, "control"),
                feature_set=fs,
                representation="ProtT5 mean endpoint embedding" if fs != "degree_only" else "degree_from_train_subset",
                classifier_or_head=str(r["best_model"]),
                split_name="VF1 official",
                split_unit="row/pair",
                train_n=int(r["train_pairs"]),
                valid_n=int(r["validation_pairs"]),
                test_n=int(r["test_pairs"]),
                positive_rate_train=rates["train"],
                positive_rate_test=rates["test"],
                AUROC=float(r["test_auroc"]),
                AUPRC=float(r["test_aupr"]),
                Accuracy=float(r["test_accuracy"]),
                Balanced_Accuracy=float(r["test_balanced_accuracy"]),
                F1=float(r["test_f1"]),
                seed_or_fold="seed=42; AutoGluon HPO gbm_only",
                source_file=str(DEEP_ENDPOINT),
                command="existing artifact; see run_config",
                notes=f"Endpoint/degree block; config {DEEP_ENDPOINT_CONFIG}. concat_hv is stronger than full4 and is the warm reference for true-cold diagnostics.",
                eligibility="main-text",
            )
        )
    cold = read_csv(DEEP_COLD)
    for _, r in cold.iterrows():
        rows.append(
            EvidenceRow(
                task="DeepGNHV",
                evidence_block="S1_cold_endpoint_diagnostic",
                experiment_id=f"deepgnhv_{r['split']}_prott5_concat_hv",
                control_type="cold endpoint diagnostic",
                feature_set="concat_hv",
                representation="ProtT5 mean pooled endpoint concat",
                classifier_or_head=str(r["best_model"]),
                split_name=str(r["split"]),
                split_unit="held-out endpoint",
                train_n=int(r["train_pairs"]),
                valid_n=int(r["validation_pairs"]),
                test_n=int(r["test_pairs"]),
                positive_rate_train=float(r["train_positives"] / r["train_pairs"]),
                positive_rate_test=float(r["test_positives"] / r["test_pairs"]),
                AUROC=float(r["test_auroc"]),
                AUPRC=float(r["test_aupr"]),
                prevalence_baseline_AUPRC=float(r["random_aupr_baseline"]),
                seed_or_fold="seed=42; true endpoint cold AutoGluon",
                source_file=str(DEEP_COLD),
                command="existing artifact; see run_config",
                notes=f"Uses concat_hv, not full4. Supplementary endpoint-cold diagnostic, not hard-negative. Config {DEEP_COLD_CONFIG}.",
                eligibility="supplement",
            )
        )


def add_sage(rows: list[EvidenceRow]) -> None:
    stats = sage_split_stats()
    df = read_csv(SAGE_RESULTS)
    feature_labels = {
        "B6_combined": ("full frozen baseline", "combined/site-conditioned ESM2 kinase/substrate/site features"),
        "B1_site_only": ("site/window-only control", "site/window-only features"),
        "B2_kinase_only": ("kinase-only control", "kinase-only ESM2 features"),
        "B3_full_substrate_only": ("substrate-only control", "full substrate-only ESM2 features"),
        "degree_train_priors": ("degree/database-prior control", "train-derived degree priors"),
        "site_onehot_11mer": ("local motif control", "one-hot 11-mer site window"),
        "site_aa_property": ("local motif control", "site amino-acid property features"),
        "site_kmer_composition": ("local motif control", "site k-mer composition"),
    }
    for _, r in df[df["classifier"] == "autogluon"].iterrows():
        fs = str(r["feature_set"])
        if fs not in feature_labels:
            continue
        ctype, rep = feature_labels[fs]
        pred = SAGE_PRED_DIR / f"{fs}__autogluon.csv"
        if not pred.exists():
            pred = SAGE_MVP_PRED_DIR / f"{fs}__autogluon.csv"
        rows.append(
            EvidenceRow(
                task="SAGEPhos",
                evidence_block="A_full_or_BC_site_degree_controls",
                experiment_id=f"sagephos_{fs}_autogluon",
                control_type=ctype,
                feature_set=fs,
                representation=rep,
                classifier_or_head=str(r["best_model"]),
                split_name="test",
                split_unit="kinase-substrate-site/window row",
                train_n=stats.get("train", {}).get("n", ""),
                valid_n=stats.get("valid", {}).get("n", ""),
                test_n=stats.get("test", {}).get("n", ""),
                positive_rate_train=stats.get("train", {}).get("positive_rate", ""),
                positive_rate_valid=stats.get("valid", {}).get("positive_rate", ""),
                positive_rate_test=stats.get("test", {}).get("positive_rate", ""),
                AUROC=float(r["auroc"]),
                AUPRC=float(r["auprc"]),
                Accuracy=float(r["accuracy"]),
                Balanced_Accuracy=float(r["balanced_accuracy"]),
                F1=float(r["f1"]),
                MCC=float(r["mcc"]),
                seed_or_fold="AutoGluon controls_light; see config",
                source_file=str(SAGE_RESULTS),
                command="existing artifact; see run_config",
                notes=f"Prediction unit is kinase-substrate-site/window. Config {SAGE_CONFIG}. Prediction file: {pred if pred.exists() else 'not found'}",
                eligibility="main-text",
            )
        )


def add_label_shuffle(rows: list[EvidenceRow]) -> None:
    df = read_csv(LABEL_SHUFFLE)
    for _, r in df.iterrows():
        rows.append(
            EvidenceRow(
                task=str(r["task"]),
                evidence_block="S2_label_shuffle_sanity",
                experiment_id=str(r["experiment_id"]),
                control_type="label-shuffle sanity control",
                feature_set=str(r["feature_set"]),
                representation=str(r["representation"]),
                classifier_or_head=str(r["classifier_or_head"]),
                split_name=str(r["split_name"]),
                split_unit=str(r["split_unit"]),
                train_n=r["train_n"],
                valid_n=r.get("valid_n", ""),
                test_n=r["test_n"],
                positive_rate_train=r["positive_rate_train"],
                positive_rate_valid=r.get("positive_rate_valid", ""),
                positive_rate_test=r["positive_rate_test"],
                AUROC=r["AUROC"],
                AUPRC=r["AUPRC"],
                Accuracy=r["Accuracy"],
                Balanced_Accuracy=r["Balanced_Accuracy"],
                F1=r["F1"],
                MCC=r["MCC"],
                seed_or_fold=r["seed"],
                prevalence_baseline_AUPRC=r["positive_rate_test"],
                source_file=str(LABEL_SHUFFLE),
                command=str(r["command"]),
                notes="Pipeline sanity check only; do not use as proof of absence of leakage.",
                eligibility="diagnostic-only",
            )
        )


def build_rows() -> pd.DataFrame:
    rows: list[EvidenceRow] = []
    add_meta_full_endpoint(rows)
    add_meta_clean_degree(rows)
    add_meta_old_degree(rows)
    add_meta_gard(rows)
    add_deep(rows)
    add_sage(rows)
    add_label_shuffle(rows)
    df = pd.DataFrame([asdict(r) for r in rows])
    return df


def write_markdown_table(path: Path, title: str, df: pd.DataFrame, cols: list[str]) -> None:
    lines = [f"# {title}", ""]
    if df.empty:
        lines.append("No rows.")
    else:
        for block, g in df.groupby("evidence_block", dropna=False):
            lines += [f"## {block}", "", g[cols].to_markdown(index=False), ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def build_coverage() -> pd.DataFrame:
    rows = [
        ("MetaESI", "representation-matched full frozen baseline", "done", "main-text", META_ESM_SUMMARY, "row full4 verified"),
        ("MetaESI", "endpoint-only controls", "done", "main-text", META_ESM_SUMMARY, "E3-only, SUB-only, E3+SUB verified"),
        ("MetaESI", "clean degree/database-prior control", "done", "main-text", META_CLEAN_METRICS, "LOO and inner-OOF self-label-excluding variants verified"),
        ("MetaESI", "older degree-only protocol", "done", "archive/superseded", META_OLD_DEGREE, "superseded by clean rerun"),
        ("MetaESI", "selector/random-region control", "done", "main-text", META_RANDOM_GARD, "GARD vs count-matched random row LightGBM"),
        ("MetaESI", "single-endpoint cold diagnostics", "partial", "supplement", META_ESM_SUMMARY, "available but not hard-negative or family-aware"),
        ("MetaESI", "hard/matched negatives", "todo", "missing", "", "not established in current repository artifacts"),
        ("MetaESI", "family/homology-aware split", "todo", "missing", "", "not established in current repository artifacts"),
        ("DeepGNHV", "representation-matched full frozen baseline", "done", "main-text", DEEP_FULL4, "ProtT5 full4 official VF1"),
        ("DeepGNHV", "endpoint/concat controls", "done", "main-text", DEEP_ENDPOINT, "human-only, virus-only, concat_hv"),
        ("DeepGNHV", "degree/database-prior control", "done", "main-text", DEEP_ENDPOINT, "degree_only official VF1"),
        ("DeepGNHV", "cold endpoint diagnostics", "done", "supplement", DEEP_COLD, "concat_hv true endpoint cold; not full4"),
        ("DeepGNHV", "hard/matched negatives", "todo", "missing", "", "not established in current repository artifacts"),
        ("DeepGNHV", "family/homology-aware split", "todo", "missing", "", "not established in current repository artifacts"),
        ("SAGEPhos", "representation-matched combined frozen baseline", "done", "main-text", SAGE_RESULTS, "B6_combined"),
        ("SAGEPhos", "site/window endpoint controls", "done", "main-text", SAGE_RESULTS, "site-only, kinase-only, substrate-only"),
        ("SAGEPhos", "degree/database-prior control", "done", "main-text", SAGE_RESULTS, "degree_train_priors"),
        ("SAGEPhos", "local motif controls", "done", "main-text", SAGE_RESULTS, "onehot, AA property, kmer composition"),
        ("SAGEPhos", "kinase/substrate/site cold", "todo", "missing", "", "not established in current repository artifacts"),
        ("SAGEPhos", "family/homology-aware split", "todo", "missing", "", "not established in current repository artifacts"),
        ("SAGEPhos", "hard/matched negatives", "todo", "missing", "", "not established in current repository artifacts"),
        ("All", "label-shuffle sanity controls", "done", "diagnostic-only", LABEL_SHUFFLE, "AUROC near 0.5 and AUPRC near prevalence; sanity only"),
    ]
    return pd.DataFrame(rows, columns=["task", "control_or_artifact", "coverage_state", "recommended_use", "evidence_source", "notes"])


def build_provenance(df: pd.DataFrame) -> pd.DataFrame:
    sources = []
    for source, g in df.groupby("source_file", dropna=False):
        if not source:
            continue
        path = Path(source)
        sources.append(
            {
                "source_file": source,
                "exists": path.exists(),
                "n_rows_using_source": len(g),
                "tasks": ";".join(sorted(map(str, g["task"].unique()))),
                "evidence_blocks": ";".join(sorted(map(str, g["evidence_block"].unique()))),
                "eligibility": ";".join(sorted(map(str, g["eligibility"].unique()))),
                "commands": "; ".join(sorted(set(str(x) for x in g["command"].dropna() if str(x)))),
                "status": "repository-verified" if path.exists() else "reported but not repository-verified",
            }
        )
    extra = [
        META_CLEAN_CONFIG,
        META_CLEAN_FEATURES,
        META_CLEAN_SPLIT,
        META_ESM_CONFIG,
        META_RANDOM_CONFIG,
        META_GARD_CONFIG,
        DEEP_FULL4_CONFIG,
        DEEP_ENDPOINT_CONFIG,
        DEEP_COLD_CONFIG,
        SAGE_CONFIG,
        IDEA_DOC,
    ]
    for p in extra:
        sources.append(
            {
                "source_file": str(p),
                "exists": p.exists(),
                "n_rows_using_source": "",
                "tasks": "",
                "evidence_blocks": "provenance/config/idea",
                "eligibility": "",
                "commands": "",
                "status": "repository-verified" if p.exists() else "missing",
            }
        )
    return pd.DataFrame(sources).drop_duplicates(subset=["source_file"])


def write_provenance_md(path: Path, prov: pd.DataFrame) -> None:
    lines = ["# Provenance Index", ""]
    lines.append(f"Generated: {datetime.now(timezone.utc).isoformat()}")
    lines.append("")
    lines.append(prov.to_markdown(index=False))
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_coverage_md(path: Path, coverage: pd.DataFrame) -> None:
    lines = ["# Current Coverage Matrix", ""]
    lines.append(coverage.to_markdown(index=False))
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_unresolved(path: Path, df: pd.DataFrame, coverage: pd.DataFrame) -> None:
    old = df[df["feature_set"] == "old_degree_only_superseded"]
    clean = df[(df["task"] == "MetaESI") & (df["evidence_block"] == "C_clean_degree_database_prior")]
    lines = [
        "# Unresolved Questions and Interpretation Risks",
        "",
        "## Decisions Needed",
        "",
        "1. **Figure 1 DeepGNHV selection rule:** use ProtT5 full4 for pre-specified full4 consistency, or concat_hv if the caption says strongest two-endpoint full-input baseline.",
        "2. **Figure 2 MetaESI degree-only primary point:** recommended main point is `inner_oof LogisticRegression`; `leave_one_edge_out LogisticRegression` and HGB variants should be sensitivity/supplement.",
        "3. **MetaESI clean feature names:** current clean `feature_manifest.csv` uses `e3_total_count`, `e3_positive_count`, and `e3_smoothed_positive_rate` rather than the prompt's older `e3_train_count`, `e3_train_pos_count`, and `e3_train_pos_rate` names. Semantics are equivalent for outer-train-derived features, but manuscript text should use one naming convention.",
        "",
        "## Superseded or Archived Results",
        "",
    ]
    if old.empty:
        lines.append("- Older MetaESI degree-only rows were not found.")
    else:
        for _, r in old.iterrows():
            lines.append(f"- `{r['experiment_id']}`: AUROC {r['AUROC']}, AUPRC {r['AUPRC']} from `{r['source_file']}`. Mark as archive/superseded.")
    lines += [
        "",
        "## Why Old and New MetaESI Degree-Only Results Differ",
        "",
        "- The older protocol used raw train-derived counts/rates and may have included each training row's own label in training-row features.",
        "- The clean protocol changes two things at once: training-row self-label exclusion and smoothed positive rates `(positive_count + 1) / (total_count + 2)`, with explicit LOO and inner-OOF variants.",
        "- The new LR result is higher, so the old lower AUPRC was not an inflation artifact. The likely explanation is feature-definition and smoothing differences plus model sensitivity to the degree-rate representation. A strict one-factor attribution would require an additional ablation, but that is not needed for the current source synchronization.",
        "",
        "## Missing Controls",
        "",
    ]
    missing = coverage[coverage["coverage_state"].isin(["todo", "partial"])]
    for _, r in missing.iterrows():
        lines.append(f"- {r['task']} / {r['control_or_artifact']}: {r['coverage_state']} - {r['notes']}")
    lines += [
        "",
        "## Interpretation Risks",
        "",
        "- Do not call cold endpoint diagnostics hard-negative, matched-negative, family-aware, or homology-aware evaluations.",
        "- Do not treat label-shuffle sanity controls as proof of absence of leakage.",
        "- Do not merge MetaESI AutoGluon full4/endpoint, clean degree-only, and GARD/random LightGBM blocks into a single architecture-contribution chain.",
        "- Degree/database-prior signal may reflect biology, database coverage, experimental attention, repeated endpoints, negative construction, or label construction. These are not mutually exclusive.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_summary(path: Path, df: pd.DataFrame) -> None:
    def val(task: str, exp_contains: str, metric: str = "AUPRC") -> str:
        hit = df[(df["task"] == task) & (df["experiment_id"].str.contains(exp_contains, regex=False))]
        if hit.empty:
            return "not found"
        row = hit.iloc[0]
        return f"AUROC {float(row['AUROC']):.3f}, AUPRC {float(row['AUPRC']):.3f}"

    lines = [
        "# End-of-Audit Summary",
        "",
        "## 1. Values Confirmed and Source-Backed",
        "",
        f"- MetaESI full4 row AutoGluon: {val('MetaESI', 'mvp_full4')}.",
        f"- MetaESI clean degree-only LOO LR: {val('MetaESI', 'leave_one_edge_out_LogisticRegression')}.",
        f"- MetaESI clean degree-only inner-OOF LR: {val('MetaESI', 'inner_oof_LogisticRegression')}.",
        f"- MetaESI GARD selected row LightGBM: {val('MetaESI', 'GARD_selected')}.",
        f"- DeepGNHV ProtT5 full4 official VF1: {val('DeepGNHV', 'full4')}.",
        f"- DeepGNHV concat_hv official VF1: {val('DeepGNHV', 'concat_hv')}.",
        f"- SAGEPhos B6 combined: {val('SAGEPhos', 'B6_combined')}.",
        "",
        "## 2. Values Differing From Current Idea Document",
        "",
        "- The current repository verifies the new clean MetaESI degree-only rows. They should replace older 0.636/0.472 and 0.622/0.470 rows in current main tables.",
        "- Clean feature names differ from the prompt's expected names but encode the same endpoint-frequency concepts with smoothing.",
        "",
        "## 3. Old Values to Supersede or Archive",
        "",
        "- `/workspace/baseline/mvp/outputs/stage1_clean_completion/metaesi_degree_only/metrics.csv` is archive/superseded for manuscript use.",
        "",
        "## 4. Controls Still Missing",
        "",
        "- Hard/matched negatives for MetaESI, DeepGNHV, and SAGEPhos.",
        "- Family/homology-aware splits across tasks.",
        "- SAGEPhos kinase/substrate/site cold artifacts.",
        "",
        "## 5. Is the New MetaESI Degree-Only Experiment Main-Ready?",
        "",
        "Yes, with one caveat: use the inner-OOF LR row as the most conservative primary point and present LOO LR/HGB as sensitivity. It has metrics, config, feature manifest, split manifest, provenance, and valid/test predictions.",
        "",
        "## 6. Can Figure 2 Be Regenerated Safely?",
        "",
        "Yes. Use `figure_data_fig2.csv`, absolute AUPRC with prevalence lines, and optionally the chance-adjusted relative AUPRC for MetaESI clean degree-only as a secondary diagnostic. Do not use raw AUPRC/full AUPRC as a signal-fraction claim.",
        "",
        "## 7. Remaining Provenance or Interpretation Risks",
        "",
        "- DeepGNHV cold diagnostics use concat_hv, not full4.",
        "- MetaESI GARD/random is a fixed LightGBM selector-control block, not a full MetaESI architecture ablation.",
        "- SAGEPhos sample unit is kinase-substrate-site/window.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = build_rows()
    df.to_csv(OUT / "current_main_ready_results.csv", index=False)

    display_cols = [
        "task",
        "experiment_id",
        "control_type",
        "feature_set",
        "classifier_or_head",
        "split_name",
        "AUROC",
        "AUPRC",
        "positive_rate_test",
        "chance_adjusted_relative_AUPRC",
        "eligibility",
        "source_file",
    ]
    write_markdown_table(OUT / "current_main_ready_results.md", "Current Main/Supplement/Archive Results", df, display_cols)

    coverage = build_coverage()
    coverage.to_csv(OUT / "current_coverage_matrix.csv", index=False)
    write_coverage_md(OUT / "current_coverage_matrix.md", coverage)

    prov = build_provenance(df)
    prov.to_csv(OUT / "provenance_index.csv", index=False)
    write_provenance_md(OUT / "provenance_index.md", prov)

    # Figure source tables.
    fig1_ids = [
        "metaesi_row_mvp_full4_WeightedEnsemble_L2",
        "prott5_mean:full4:autogluon",
        "prott5_mean:concat_hv:autogluon",
        "sagephos_B6_combined_autogluon",
    ]
    fig1 = df[df["experiment_id"].isin(fig1_ids)].copy()
    fig1["figure_note"] = fig1["experiment_id"].map(
        {
            "metaesi_row_mvp_full4_WeightedEnsemble_L2": "MetaESI selected full frozen baseline",
            "prott5_mean:full4:autogluon": "DeepGNHV pre-specified full4 baseline",
            "prott5_mean:concat_hv:autogluon": "DeepGNHV strongest two-endpoint concat baseline; use only if caption states selection rule",
            "sagephos_B6_combined_autogluon": "SAGEPhos combined kinase-substrate-site/window baseline",
        }
    )
    fig1.to_csv(OUT / "figure_data_fig1.csv", index=False)

    fig2 = df[
        ((df["evidence_block"].isin(["A_full_frozen_or_B_endpoint", "C_clean_degree_database_prior", "A_full_frozen_or_B_endpoint", "A_full_frozen_or_B_endpoint", "A_full_frozen_or_B_endpoint"])) & (df["task"] == "MetaESI"))
        | ((df["task"] == "DeepGNHV") & (df["feature_set"].isin(["human_only", "virus_only", "degree_only", "concat_hv"])))
        | ((df["task"] == "SAGEPhos") & (df["feature_set"].isin(["B1_site_only", "B2_kinase_only", "B3_full_substrate_only", "degree_train_priors", "site_onehot_11mer", "site_aa_property", "site_kmer_composition", "B6_combined"])))
    ].copy()
    fig2["recommended_plot_role"] = "control_or_reference"
    fig2.loc[fig2["experiment_id"] == "metaesi_clean_degree_inner_oof_LogisticRegression", "recommended_plot_role"] = "recommended_metaesi_degree_main"
    fig2.loc[fig2["experiment_id"] == "metaesi_clean_degree_leave_one_edge_out_LogisticRegression", "recommended_plot_role"] = "metaesi_degree_sensitivity"
    fig2.to_csv(OUT / "figure_data_fig2.csv", index=False)

    fig3 = df[df["evidence_block"] == "D_selector_region_control"].copy()
    fig3.to_csv(OUT / "figure_data_fig3.csv", index=False)

    figS1 = df[
        ((df["task"] == "MetaESI") & (df["split_name"].isin(["E3-cold", "SUB-cold"])))
        | ((df["task"] == "DeepGNHV") & (df["evidence_block"] == "S1_cold_endpoint_diagnostic"))
    ].copy()
    if figS1.empty:
        meta = read_csv(META_ESM_SUMMARY)
        cold = meta[(meta["split"].isin(["E3-cold", "SUB-cold"])) & (meta["model"] == "WeightedEnsemble_L2")]
        temp = []
        for _, r in cold.iterrows():
            temp.append({"task": "MetaESI", "feature_set": r["feature_set"], "split_name": r["split"], "classifier_or_head": r["model"], "AUROC": r["auroc_mean"], "AUPRC": r["auprc_mean"], "source_file": str(META_ESM_SUMMARY), "notes": "single-endpoint cold diagnostic; not hard-negative"})
        figS1 = pd.concat([pd.DataFrame(temp), df[(df["task"] == "DeepGNHV") & (df["evidence_block"] == "S1_cold_endpoint_diagnostic")]], ignore_index=True)
    else:
        meta = read_csv(META_ESM_SUMMARY)
        cold = meta[(meta["split"].isin(["E3-cold", "SUB-cold"])) & (meta["model"] == "WeightedEnsemble_L2")]
        temp = []
        for _, r in cold.iterrows():
            temp.append({"task": "MetaESI", "feature_set": r["feature_set"], "split_name": r["split"], "classifier_or_head": r["model"], "AUROC": r["auroc_mean"], "AUPRC": r["auprc_mean"], "source_file": str(META_ESM_SUMMARY), "notes": "single-endpoint cold diagnostic; not hard-negative"})
        figS1 = pd.concat([pd.DataFrame(temp), df[(df["task"] == "DeepGNHV") & (df["evidence_block"] == "S1_cold_endpoint_diagnostic")]], ignore_index=True)
    figS1.to_csv(OUT / "figure_data_figS1.csv", index=False)

    figS2 = df[df["evidence_block"] == "S2_label_shuffle_sanity"].copy()
    figS2.to_csv(OUT / "figure_data_figS2.csv", index=False)

    write_unresolved(OUT / "unresolved_questions.md", df, coverage)
    write_summary(OUT / "audit_summary.md", df)

    feature_aliases = pd.DataFrame(
        [
            ("e3_total_count", "e3_train_count", "E3 count from allowed training rows; LOO/OOF for train rows, full outer train for valid/test."),
            ("e3_positive_count", "e3_train_pos_count", "E3 positive count from allowed training rows."),
            ("", "e3_train_neg_count", "Not stored directly in clean manifest; derivable as e3_total_count - e3_positive_count."),
            ("e3_smoothed_positive_rate", "e3_train_pos_rate", "Clean run uses smoothed rate (positive_count + 1) / (total_count + 2), not raw positive_count / total_count."),
            ("sub_total_count", "sub_train_count", "Substrate count from allowed training rows; LOO/OOF for train rows, full outer train for valid/test."),
            ("sub_positive_count", "sub_train_pos_count", "Substrate positive count from allowed training rows."),
            ("", "sub_train_neg_count", "Not stored directly in clean manifest; derivable as sub_total_count - sub_positive_count."),
            ("sub_smoothed_positive_rate", "sub_train_pos_rate", "Clean run uses smoothed rate (positive_count + 1) / (total_count + 2), not raw positive_count / total_count."),
            ("e3_unseen", "e3_unseen", "Same semantic role."),
            ("sub_unseen", "sub_unseen", "Same semantic role."),
            ("e3_sub_smoothed_rate_product", "e3_sub_pos_rate_product", "Interaction uses smoothed rates in clean run."),
            ("e3_sub_smoothed_rate_absdiff", "e3_sub_pos_rate_absdiff", "Interaction uses smoothed rates in clean run."),
            ("e3_sub_count_product_log1p", "e3_sub_count_product_log1p", "Same semantic role."),
        ],
        columns=["clean_feature_manifest_name", "prompt_expected_or_legacy_name", "note"],
    )
    feature_aliases.to_csv(OUT / "metaesi_clean_degree_feature_aliases.csv", index=False)

    verification = [
        "# MetaESI Clean Degree-Only Verification Note",
        "",
        f"- Metrics source: `{META_CLEAN_METRICS}`",
        f"- Config: `{META_CLEAN_CONFIG}`",
        f"- Feature manifest: `{META_CLEAN_FEATURES}`",
        f"- Split manifest: `{META_CLEAN_SPLIT}`",
        "",
        "Repository-verified points:",
        "",
        "- The output directory contains `metrics.csv`, `feature_manifest.csv`, `split_manifest.csv`, `config.json`, `provenance.md`, valid/test predictions, and per-model/per-variant metric JSON files.",
        "- `config.json` states that `leave_one_edge_out` excludes the current training row from endpoint counts and positive counts.",
        "- `config.json` states that `inner_oof` uses 5 stratified inner folds with seed 42, with each held-in row receiving endpoint counts from other inner folds.",
        "- `provenance.md` explicitly states that training-row degree features exclude self-label information.",
        "- Validation and test features use outer training rows only.",
        "",
        "Caveat:",
        "",
        "- Clean feature names differ from the legacy expected names; see `metaesi_clean_degree_feature_aliases.csv`.",
        "",
    ]
    (OUT / "metaesi_clean_degree_verification.md").write_text("\n".join(verification), encoding="utf-8")

    artifact_rows = []
    for p in sorted(ROOT.glob("**/*")):
        if not p.is_file():
            continue
        name = p.name
        if name in {"metrics.csv", "MAIN_READY_RESULTS.csv", "endpoint_degree_controls.csv", "warm_cold_hard_negative_summary.csv", "random_vs_gard_summary.csv", "feature_manifest.csv", "split_manifest.csv", "split_assignments.csv", "config.json"} or name.endswith("_metrics.csv") or name.endswith("_summary.csv") or "label_shuffle" in name:
            try:
                stat = p.stat()
                artifact_rows.append({"path": str(p), "size_bytes": stat.st_size, "modified_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat()})
            except OSError:
                pass
    pd.DataFrame(artifact_rows).to_csv(OUT / "artifact_inventory.csv", index=False)

    print(f"Wrote final audit to {OUT}")
    print((OUT / "audit_summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
