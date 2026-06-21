#!/usr/bin/env python3
import argparse
import csv
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from tqdm.auto import tqdm


def parse_args():
    ap = argparse.ArgumentParser(
        description="Generate GARD upstream RD/A/PAE HDF5 features for proteins used by the MetaESI benchmark."
    )
    ap.add_argument("--metaesi_root", type=Path, default=Path("/workspace/MetaESI"))
    ap.add_argument(
        "--pairs_csv",
        type=Path,
        default=Path("/workspace/baseline/mvp/outputs/prepared_dataset_audit/expanded_pairs_1pos_2neg.csv"),
    )
    ap.add_argument(
        "--pdb_dir",
        type=Path,
        default=Path("/workspace/data/metaesi/raw/alphafold2_pdb_v6"),
    )
    ap.add_argument(
        "--pae_dir",
        type=Path,
        default=Path("/workspace/data/metaesi/raw/alphafold2_pae_v6"),
    )
    ap.add_argument(
        "--pdb_version",
        default="v6",
    )
    ap.add_argument(
        "--output_hdf5",
        type=Path,
        default=Path("/workspace/data/metaesi/features/GARD_features_pdb_v6_pae_v6_required.hdf5"),
    )
    ap.add_argument(
        "--failures_csv",
        type=Path,
        default=Path("/workspace/data/metaesi/features/gard_feature_failures_pdb_v6_pae_v6_required.csv"),
    )
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None)
    return ap.parse_args()


def init_worker(metaesi_root: str, pdb_dir: str, pae_dir: str, pdb_version: str):
    global LOAD_FEATURES, PDB_DIR, PAE_DIR, PDB_VERSION
    sys.path.insert(0, metaesi_root)
    from gard.preprocessing.preprocessing_features import load_features

    LOAD_FEATURES = load_features
    PDB_DIR = pdb_dir
    PAE_DIR = pae_dir
    PDB_VERSION = pdb_version


def compute_one(protein_id: str):
    try:
        name, rd, adj, pae = LOAD_FEATURES(protein_id, PDB_DIR, PAE_DIR, PDB_VERSION)
        return {
            "ok": True,
            "protein_id": name,
            "rd": rd.astype(np.float32, copy=False),
            "adj": adj.astype(np.float32, copy=False),
            "pae": pae.astype(np.float32, copy=False),
            "error": "",
        }
    except Exception as exc:
        return {
            "ok": False,
            "protein_id": protein_id,
            "rd": None,
            "adj": None,
            "pae": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def required_proteins(pairs_csv: Path) -> list[str]:
    pairs = pd.read_csv(pairs_csv)
    return sorted(set(pairs["E3"].astype(str)) | set(pairs["SUB"].astype(str)))


def has_inputs(protein_id: str, pdb_dir: Path, pae_dir: Path, pdb_version: str) -> bool:
    return (pdb_dir / f"AF-{protein_id}-F1-model_{pdb_version}.pdb").exists() and (
        pae_dir / f"AF-{protein_id}-F1-pae.json"
    ).exists()


def append_failure(path: Path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["protein_id", "stage", "error"])
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main():
    args = parse_args()
    t0 = time.perf_counter()
    proteins = required_proteins(args.pairs_csv)
    args.output_hdf5.parent.mkdir(parents=True, exist_ok=True)
    args.failures_csv.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(args.output_hdf5, "a") as h5:
        existing = set(h5.keys())

    missing_inputs = [p for p in proteins if not has_inputs(p, args.pdb_dir, args.pae_dir, args.pdb_version)]
    for p in missing_inputs:
        append_failure(args.failures_csv, {"protein_id": p, "stage": "input_check", "error": "missing PDB or PAE"})

    todo = [p for p in proteins if p not in existing and p not in set(missing_inputs)]
    if args.limit is not None:
        todo = todo[: args.limit]

    print(
        f"required={len(proteins)} existing={len(existing)} missing_inputs={len(missing_inputs)} "
        f"todo={len(todo)} workers={args.workers}",
        flush=True,
    )
    if missing_inputs:
        print(f"missing input examples: {missing_inputs[:20]}", flush=True)

    written = 0
    failed = 0
    with h5py.File(args.output_hdf5, "a") as h5, Pool(
        processes=args.workers,
        initializer=init_worker,
        initargs=(str(args.metaesi_root), str(args.pdb_dir), str(args.pae_dir), args.pdb_version),
    ) as pool:
        for result in tqdm(pool.imap_unordered(compute_one, todo), total=len(todo), desc="GARD upstream features"):
            protein_id = result["protein_id"]
            if not result["ok"]:
                failed += 1
                append_failure(
                    args.failures_csv,
                    {"protein_id": protein_id, "stage": "compute", "error": result["error"]},
                )
                continue
            if protein_id in h5:
                continue
            group = h5.create_group(protein_id)
            group.create_dataset("RD", data=result["rd"])
            group.create_dataset("A", data=result["adj"])
            group.create_dataset("PAE", data=result["pae"])
            written += 1
            if written % 25 == 0:
                h5.flush()

    elapsed = time.perf_counter() - t0
    with h5py.File(args.output_hdf5, "r") as h5:
        total = len(h5.keys())
    print(f"done written={written} failed={failed} hdf5_total={total} elapsed_sec={elapsed:.1f}", flush=True)


if __name__ == "__main__":
    main()
