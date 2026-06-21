#!/usr/bin/env python3
"""Summarize how much sequence is retained by MetaESI/GARD selection."""

import argparse
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DEFAULT_COUNTS = ROOT / "outputs/gard_selected_pooling_baseline_20260610/gard_selected_residue_counts.csv"
DEFAULT_PAIRS = ROOT / "outputs/gard_selected_pooling_baseline_20260610/expanded_pairs_used.csv"
DEFAULT_FASTA = Path("/workspace/MetaESI/data/human/features/MetaESI_seq.fasta")
DEFAULT_SUB_H5 = Path("/workspace/MetaESI/data/human/features/MetaESI_features_sub.hdf5")
DEFAULT_OUT = ROOT / "outputs/gard_selection_coverage_stats"

BLUE_DARK = "#1f5a93"
BLUE_MED = "#5a9bd5"
BLUE_LIGHT = "#9dccf0"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--counts_csv", type=Path, default=DEFAULT_COUNTS)
    p.add_argument("--pairs_csv", type=Path, default=DEFAULT_PAIRS)
    p.add_argument("--fasta", type=Path, default=DEFAULT_FASTA)
    p.add_argument("--sub_hdf5", type=Path, default=DEFAULT_SUB_H5)
    p.add_argument("--out_dir", type=Path, default=DEFAULT_OUT)
    return p.parse_args()


def read_fasta_lengths(path: Path) -> dict[str, int]:
    lengths = {}
    current = None
    seq_parts = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current is not None:
                    lengths[current] = sum(len(x) for x in seq_parts)
                current = line[1:]
                seq_parts = []
            else:
                seq_parts.append(line)
    if current is not None:
        lengths[current] = sum(len(x) for x in seq_parts)
    return lengths


def load_sub_fragment_stats(path: Path, protein_ids: list[str]) -> pd.DataFrame:
    rows = []
    with h5py.File(path, "r") as f:
        for pid in protein_ids:
            if pid not in f:
                rows.append({"protein_id": pid, "sub_num_fragments_hdf5": 0, "sub_max_fragment_length": 0})
                continue
            group = f[pid]
            lengths = []
            for key in group.keys():
                if key.isdigit():
                    arr = group[key]
                    lengths.append(int(arr.shape[0]))
            rows.append(
                {
                    "protein_id": pid,
                    "sub_num_fragments_hdf5": len(lengths),
                    "sub_max_fragment_length": max(lengths) if lengths else 0,
                }
            )
    return pd.DataFrame(rows)


def describe_series(name: str, s: pd.Series) -> dict:
    q = s.dropna().quantile([0.25, 0.5, 0.75])
    return {
        "metric": name,
        "n": int(s.notna().sum()),
        "mean": float(s.mean()),
        "std": float(s.std()),
        "min": float(s.min()),
        "q25": float(q.loc[0.25]),
        "median": float(q.loc[0.5]),
        "q75": float(q.loc[0.75]),
        "max": float(s.max()),
    }


def save_hist(path: Path, values: pd.Series, title: str, xlabel: str, bins=40):
    plt.figure(figsize=(7, 4.5))
    plt.hist(values.dropna(), bins=bins, color=BLUE_MED, edgecolor="white")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Protein count")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def main():
    args = parse_args()
    plots_dir = args.out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    counts = pd.read_csv(args.counts_csv)
    pairs = pd.read_csv(args.pairs_csv)
    lengths = read_fasta_lengths(args.fasta)

    counts["protein_id"] = counts["protein_id"].astype(str)
    counts["protein_length"] = counts["protein_id"].map(lengths)
    missing_len = counts[counts["protein_length"].isna()]["protein_id"].tolist()
    if missing_len:
        raise ValueError(f"Missing FASTA length for {len(missing_len)} proteins, examples: {missing_len[:10]}")

    frag_stats = load_sub_fragment_stats(args.sub_hdf5, counts["protein_id"].tolist())
    protein = counts.merge(frag_stats, on="protein_id", how="left")
    protein["e3_selected_fraction"] = protein["e3_selected_residue_count"] / protein["protein_length"]
    protein["sub_selected_fraction"] = protein["sub_selected_residue_count"] / protein["protein_length"]
    protein["role_total_selected_count"] = protein["e3_selected_residue_count"] + protein["sub_selected_residue_count"]
    protein["role_total_selected_fraction"] = protein["role_total_selected_count"] / protein["protein_length"]
    protein.to_csv(args.out_dir / "gard_selection_protein_coverage.csv", index=False)

    pairs["E3"] = pairs["E3"].astype(str)
    pairs["SUB"] = pairs["SUB"].astype(str)
    e3_cols = protein[
        [
            "protein_id",
            "protein_length",
            "e3_selected_residue_count",
            "e3_selected_fraction",
            "e3_source",
        ]
    ].rename(
        columns={
            "protein_id": "E3",
            "protein_length": "e3_length",
            "e3_selected_residue_count": "e3_selected_count",
        }
    )
    sub_cols = protein[
        [
            "protein_id",
            "protein_length",
            "sub_selected_residue_count",
            "sub_selected_fraction",
            "sub_fragment_count",
            "sub_num_fragments_hdf5",
            "sub_max_fragment_length",
            "sub_source",
        ]
    ].rename(
        columns={
            "protein_id": "SUB",
            "protein_length": "sub_length",
            "sub_selected_residue_count": "sub_selected_count",
        }
    )
    pair_cov = pairs.merge(e3_cols, on="E3", how="left").merge(sub_cols, on="SUB", how="left")
    pair_cov["pair_total_length"] = pair_cov["e3_length"] + pair_cov["sub_length"]
    pair_cov["pair_total_selected_count"] = pair_cov["e3_selected_count"] + pair_cov["sub_selected_count"]
    pair_cov["pair_total_selected_fraction"] = pair_cov["pair_total_selected_count"] / pair_cov["pair_total_length"]
    pair_cov.to_csv(args.out_dir / "gard_selection_pair_coverage.csv", index=False)

    summary_rows = [
        describe_series("protein_e3_selected_fraction", protein["e3_selected_fraction"]),
        describe_series("protein_sub_selected_fraction", protein["sub_selected_fraction"]),
        describe_series("protein_role_total_selected_fraction", protein["role_total_selected_fraction"]),
        describe_series("protein_e3_selected_count", protein["e3_selected_residue_count"]),
        describe_series("protein_sub_selected_count", protein["sub_selected_residue_count"]),
        describe_series("protein_length", protein["protein_length"]),
        describe_series("sub_num_fragments", protein["sub_num_fragments_hdf5"]),
        describe_series("sub_max_fragment_length", protein["sub_max_fragment_length"]),
        describe_series("pair_total_selected_fraction", pair_cov["pair_total_selected_fraction"]),
        describe_series("pair_e3_selected_fraction", pair_cov["e3_selected_fraction"]),
        describe_series("pair_sub_selected_fraction", pair_cov["sub_selected_fraction"]),
    ]
    summary = pd.DataFrame(summary_rows)
    source_counts = []
    for col in ["e3_source", "sub_source"]:
        for value, n in protein[col].value_counts(dropna=False).items():
            source_counts.append({"metric": f"{col}={value}", "n": int(n)})
    pd.concat([summary, pd.DataFrame(source_counts)], ignore_index=True).to_csv(
        args.out_dir / "gard_selection_coverage_summary.csv", index=False
    )

    save_hist(plots_dir / "e3_selected_fraction_histogram.png", protein["e3_selected_fraction"], "E3 selected fraction", "selected residues / protein length")
    save_hist(plots_dir / "sub_selected_fraction_histogram.png", protein["sub_selected_fraction"], "SUB selected fraction", "selected residues / protein length")
    save_hist(
        plots_dir / "pair_total_selected_fraction_histogram.png",
        pair_cov["pair_total_selected_fraction"],
        "Pair total selected fraction",
        "(E3 selected + SUB selected) / (E3 length + SUB length)",
    )

    plt.figure(figsize=(7, 5))
    plt.scatter(protein["protein_length"], protein["e3_selected_residue_count"], s=10, alpha=0.45, label="E3 selected", color=BLUE_DARK)
    plt.scatter(protein["protein_length"], protein["sub_selected_residue_count"], s=10, alpha=0.45, label="SUB selected", color=BLUE_LIGHT)
    plt.xlabel("Protein length")
    plt.ylabel("Selected residue count")
    plt.title("Selected count vs protein length")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "selected_count_vs_protein_length_scatter.png", dpi=180)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(protein["sub_num_fragments_hdf5"].dropna(), bins=range(0, int(protein["sub_num_fragments_hdf5"].max()) + 2), color=BLUE_MED, edgecolor="white")
    axes[0].set_title("SUB fragment count")
    axes[0].set_xlabel("Number of fragments")
    axes[0].set_ylabel("Protein count")
    axes[1].hist(protein["sub_max_fragment_length"].dropna(), bins=40, color=BLUE_LIGHT, edgecolor="white")
    axes[1].set_title("SUB max fragment length")
    axes[1].set_xlabel("Residues")
    axes[1].set_ylabel("Protein count")
    fig.tight_layout()
    fig.savefig(plots_dir / "sub_fragments_and_max_fragment_length_distribution.png", dpi=180)
    plt.close(fig)

    report = [
        "# GARD Selection Coverage",
        "",
        f"Proteins analyzed: {len(protein)}",
        f"Pairs analyzed: {len(pair_cov)}",
        "",
        "## Key Summary",
        "",
        "```text",
        summary.to_string(index=False),
        "```",
        "",
        "## Source Counts",
        "",
        "```text",
        pd.DataFrame(source_counts).to_string(index=False),
        "```",
        "",
        "## Outputs",
        "",
        "- `gard_selection_protein_coverage.csv`",
        "- `gard_selection_pair_coverage.csv`",
        "- `gard_selection_coverage_summary.csv`",
        "- `plots/`",
    ]
    (args.out_dir / "report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
