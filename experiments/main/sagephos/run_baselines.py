#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sagephos_baseline.modeling import FEATURE_SETS, run_baselines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared-rows", default="/workspace/baseline/sagephos/outputs/prepared/prepared_rows.parquet")
    parser.add_argument("--embedding-root", default="/workspace/baseline/sagephos/outputs/embeddings/esm2_650m_chunkpool")
    parser.add_argument("--output-dir", default="/workspace/baseline/sagephos/outputs/runs/mvp_esm2_650m_chunkpool")
    parser.add_argument("--classifiers", nargs="+", default=["logreg", "autogluon"], choices=["logreg", "autogluon"])
    parser.add_argument("--feature-sets", nargs="+", default=list(FEATURE_SETS), choices=list(FEATURE_SETS))
    parser.add_argument("--autogluon-time-limit", type=int, default=None)
    parser.add_argument("--autogluon-presets", default="medium_quality")
    parser.add_argument("--num-cpus", type=int, default=24)
    parser.add_argument("--logreg-n-jobs", type=int, default=24)
    parser.add_argument(
        "--excluded-model-types",
        nargs="*",
        default=["KNN", "NN_TORCH", "FASTAI", "CAT", "XGB"],
        help="AutoGluon model families to skip. Default matches the light MetaESI-style profile.",
    )
    args = parser.parse_args()
    root = Path(args.embedding_root)
    run_baselines(
        prepared_rows=Path(args.prepared_rows),
        site_npz=root / "site.npz",
        kinase_npz=root / "kinase.npz",
        substrate_npz=root / "substrate.npz",
        output_dir=Path(args.output_dir),
        classifiers=args.classifiers,
        feature_sets=args.feature_sets,
        autogluon_time_limit=args.autogluon_time_limit,
        autogluon_presets=args.autogluon_presets,
        num_cpus=args.num_cpus,
        logreg_n_jobs=args.logreg_n_jobs,
        excluded_model_types=args.excluded_model_types,
    )


if __name__ == "__main__":
    main()
