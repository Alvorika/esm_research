from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


SPLITS = ("train", "valid", "test")
ESM_ALLOWED = set("ACDEFGHIKLMNPQRSTVWYXBZUOJ")
CANONICAL = set("ACDEFGHIKLMNPQRSTVWY")


@dataclass(frozen=True)
class DataPaths:
    dataset_dir: Path = Path("/workspace/SAGEPhos/data/sagephos_release")
    output_dir: Path = Path("/workspace/baseline/sagephos/outputs/prepared")


def sequence_hash(sequence: str) -> str:
    return hashlib.sha256(sequence.encode("utf-8")).hexdigest()


def clean_sequence(sequence: object) -> str:
    if not isinstance(sequence, str):
        return ""
    sequence = sequence.strip().upper().replace(" ", "")
    return "".join(ch for ch in sequence if ch in ESM_ALLOWED)


def site_sequence(sequence: object) -> str:
    if not isinstance(sequence, str):
        return ""
    # ESM has no gap token in the standard alphabet. Boundary padding should not
    # contribute to the local site representation.
    return clean_sequence(sequence.replace("-", ""))


def read_release_splits(dataset_dir: Path) -> pd.DataFrame:
    frames = []
    for split in SPLITS:
        path = dataset_dir / f"{split}.csv"
        df = pd.read_csv(path)
        df.insert(0, "row_index", range(len(df)))
        df.insert(0, "split", split)
        df.insert(0, "sample_id", [f"{split}:{i}" for i in range(len(df))])
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def prepare_release_dataset(dataset_dir: Path, output_dir: Path) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    raw = read_release_splits(dataset_dir)

    prepared = raw.copy()
    prepared["kin_seq_clean"] = prepared["kin_seq"].map(clean_sequence)
    prepared["sub_seq_clean"] = prepared["sub_seq"].map(clean_sequence)
    prepared["site_seq_clean"] = prepared["11_mer"].map(site_sequence)
    prepared["kin_seq_hash"] = prepared["kin_seq_clean"].map(sequence_hash)
    prepared["sub_seq_hash"] = prepared["sub_seq_clean"].map(sequence_hash)
    prepared["site_seq_hash"] = prepared["site_seq_clean"].map(sequence_hash)
    prepared["label"] = prepared["label"].astype(int)
    prepared["position"] = prepared["position"].astype(int)
    prepared["plddt"] = prepared["plddt"].astype(float)

    reasons = []
    for _, row in prepared.iterrows():
        row_reasons = []
        if row["kin_id"] == "Q8WZ42" and "(truncated)" in str(row["kin_seq"]).lower():
            row_reasons.append("kin_seq_contains_truncated_marker")
        if not row["kin_seq_clean"]:
            row_reasons.append("empty_clean_kin_seq")
        if not row["sub_seq_clean"]:
            row_reasons.append("empty_clean_sub_seq")
        if not row["site_seq_clean"]:
            row_reasons.append("empty_clean_site_seq")
        if row["label"] not in (0, 1):
            row_reasons.append("non_binary_label")
        reasons.append(";".join(row_reasons))
    prepared["exclusion_reason"] = reasons

    exclusions = prepared[prepared["exclusion_reason"] != ""].copy()
    kept = prepared[prepared["exclusion_reason"] == ""].copy()

    row_cols = [
        "sample_id",
        "split",
        "row_index",
        "kin_id",
        "sub_id",
        "position",
        "11_mer",
        "site_seq_clean",
        "kin_seq_clean",
        "sub_seq_clean",
        "site_seq_hash",
        "kin_seq_hash",
        "sub_seq_hash",
        "plddt",
        "label",
    ]
    kept[row_cols].to_parquet(output_dir / "prepared_rows.parquet", index=False)
    kept[row_cols].to_csv(output_dir / "prepared_rows.csv", index=False)
    exclusions.to_csv(output_dir / "exclusions.csv", index=False)

    write_unique_sequences(kept, output_dir)
    write_readiness_report(prepared, kept, exclusions, output_dir)

    return {
        "prepared_rows": output_dir / "prepared_rows.parquet",
        "prepared_rows_csv": output_dir / "prepared_rows.csv",
        "exclusions": output_dir / "exclusions.csv",
        "unique_site": output_dir / "unique_site_sequences.csv",
        "unique_kinase": output_dir / "unique_kinase_sequences.csv",
        "unique_substrate": output_dir / "unique_substrate_sequences.csv",
        "report": output_dir / "data_preparation_report.md",
    }


def write_unique_sequences(df: pd.DataFrame, output_dir: Path) -> None:
    specs = [
        ("site", "site_seq_hash", "site_seq_clean", "unique_site_sequences.csv"),
        ("kinase", "kin_seq_hash", "kin_seq_clean", "unique_kinase_sequences.csv"),
        ("substrate", "sub_seq_hash", "sub_seq_clean", "unique_substrate_sequences.csv"),
    ]
    for seq_type, hash_col, seq_col, filename in specs:
        rows = (
            df[[hash_col, seq_col]]
            .drop_duplicates()
            .rename(columns={hash_col: "seq_hash", seq_col: "sequence"})
            .copy()
        )
        rows.insert(0, "seq_type", seq_type)
        rows["length"] = rows["sequence"].str.len()
        rows = rows.sort_values(["length", "seq_hash"]).reset_index(drop=True)
        rows.to_csv(output_dir / filename, index=False)


def write_readiness_report(
    prepared: pd.DataFrame,
    kept: pd.DataFrame,
    exclusions: pd.DataFrame,
    output_dir: Path,
) -> None:
    lines = [
        "# SAGEPhos MVP Data Preparation",
        "",
        f"- Raw rows: {len(prepared)}",
        f"- Kept rows: {len(kept)}",
        f"- Excluded rows: {len(exclusions)}",
        "",
        "## Kept Rows By Split",
        "",
        "| split | rows | positives | negatives |",
        "| --- | ---: | ---: | ---: |",
    ]
    for split in SPLITS:
        part = kept[kept["split"] == split]
        lines.append(
            f"| {split} | {len(part)} | {int((part['label'] == 1).sum())} | {int((part['label'] == 0).sum())} |"
        )
    lines.extend(
        [
            "",
            "## Unique Cleaned Sequences",
            "",
            f"- Site sequences: {kept['site_seq_hash'].nunique()}",
            f"- Kinase sequences: {kept['kin_seq_hash'].nunique()}",
            f"- Substrate sequences: {kept['sub_seq_hash'].nunique()}",
            "",
            "## Long Sequence Counts",
            "",
            "| sequence | >1022 rows | unique >1022 |",
            "| --- | ---: | ---: |",
            f"| kinase | {int((kept['kin_seq_clean'].str.len() > 1022).sum())} | {kept.loc[kept['kin_seq_clean'].str.len() > 1022, 'kin_seq_hash'].nunique()} |",
            f"| substrate | {int((kept['sub_seq_clean'].str.len() > 1022).sum())} | {kept.loc[kept['sub_seq_clean'].str.len() > 1022, 'sub_seq_hash'].nunique()} |",
            "",
            "## Exclusions",
            "",
        ]
    )
    if exclusions.empty:
        lines.append("- None")
    else:
        for reason, count in exclusions["exclusion_reason"].value_counts().items():
            lines.append(f"- `{reason}`: {count}")
    (output_dir / "data_preparation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

