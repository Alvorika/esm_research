#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sagephos_baseline.embeddings import embed_sequences


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq-type", choices=["site", "kinase", "substrate"], required=True)
    parser.add_argument("--prepared-dir", default="/workspace/baseline/sagephos/outputs/prepared")
    parser.add_argument("--output-root", default="/workspace/baseline/sagephos/outputs/embeddings/esm2_650m_chunkpool")
    parser.add_argument("--model-name", default="esm2_t33_650M_UR50D")
    parser.add_argument("--long-policy", choices=["chunk_pool", "truncate_first_1022"], default="chunk_pool")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-len", type=int, default=1022)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--model-dir", default="/workspace/models/esm2")
    args = parser.parse_args()

    input_name = {
        "site": "unique_site_sequences.csv",
        "kinase": "unique_kinase_sequences.csv",
        "substrate": "unique_substrate_sequences.csv",
    }[args.seq_type]
    out_root = Path(args.output_root)
    embed_sequences(
        unique_sequences_csv=Path(args.prepared_dir) / input_name,
        output_npz=out_root / f"{args.seq_type}.npz",
        manifest_path=out_root / f"{args.seq_type}_manifest.json",
        seq_type=args.seq_type,
        model_name=args.model_name,
        long_policy=args.long_policy,
        batch_size=args.batch_size,
        max_len=args.max_len,
        limit=args.limit,
        device_name=args.device,
        model_dir=Path(args.model_dir) if args.model_dir else None,
    )


if __name__ == "__main__":
    main()
