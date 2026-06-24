#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sagephos_baseline.data import prepare_release_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default="/workspace/SAGEPhos/data/sagephos_release")
    parser.add_argument("--output-dir", default="/workspace/baseline/sagephos/outputs/prepared")
    args = parser.parse_args()
    paths = prepare_release_dataset(Path(args.dataset_dir), Path(args.output_dir))
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
