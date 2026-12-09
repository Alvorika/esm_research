"""Rebuild the paper's train/test summaries from archived benchmark metrics."""

import argparse
import csv
import re
from pathlib import Path
from statistics import mean


GROUPS = {
    "09_all": "metaesi",
    "11_deepgnhv_benchmarks": "deepgnhv",
    "11_sagephos_benchmarks": "sagephos",
    "11_3_benchmarks": "sagephos",  # Output directory of 11_sagephos_benchmark.py.
}
RUN = re.compile(r"(metaesi|deepgnhv|sagephos)_(.+)_(autogluon|sklearn)_\d{8}_\d{6}_\d{6}")
METRICS = ("AUROC", "AP", "Accuracy", "Balanced_Accuracy", "Precision", "Recall", "Specificity", "F1", "MCC")
FIELDS = (
    "experiment_group", "dataset", "experiment", "experiment_description", "backend",
    "run_id", "split", "evaluation", *METRICS, "source_file",
)
DESCRIPTIONS = {
    "concat": "Concatenated endpoint embeddings",
    "e3_cold": "Endpoint embeddings; E3-grouped cold cross-validation",
    "e3_only": "E3 embedding only",
    "full4": "E3 and substrate embeddings plus element-wise absolute difference and product",
    "prior": "Endpoint label priors",
    "prior_loo": "Endpoint label priors with training leave-one-out",
    "sub_cold": "Endpoint embeddings; substrate-grouped cold cross-validation",
    "sub_only": "Substrate embedding only",
    "human_only": "Human protein embedding only",
    "virus_only": "Viral protein embedding only",
    "kin_only": "Kinase embedding only",
    "kin_site": "Kinase and site embeddings",
    "kin_sub": "Kinase and substrate embeddings",
    "site_only": "Site embedding only",
    "sub_site": "Substrate and site embeddings",
    "cold_test": "Cold holdout using the saved concat AutoGluon model; no fitting in this run",
}
INPUTS = {
    "train": ("cv/fold_metrics.csv", "train_cv_oof_mean"),
    "test": ("test/metrics.csv", "held_out_test"),
}


def read_metrics(path, split):
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if split == "train":
        if sorted(int(row["fold"]) for row in rows) != list(range(5)):
            raise ValueError(f"Expected one row for each fold 0–4: {path}")
        return {metric: mean(float(row[metric]) for row in rows) for metric in METRICS}
    if len(rows) != 1:
        raise ValueError(f"Expected one held-out test row: {path}")
    return {metric: rows[0][metric] for metric in METRICS}


def collect(results):
    summaries = {split: {} for split in INPUTS}
    for group, expected_dataset in GROUPS.items():
        for run in sorted((results / group).glob(f"{expected_dataset}_*")):
            match = RUN.fullmatch(run.name)
            if not run.is_dir() or match is None:
                continue
            dataset, experiment, backend = match.groups()
            key = (dataset, experiment, backend)
            for split, (filename, evaluation) in INPUTS.items():
                path = run / filename
                if not path.is_file():
                    continue
                source = path.relative_to(results).as_posix()
                selected = summaries[split]
                if key in selected:
                    raise ValueError(f"Duplicate {split} result for {key}: {selected[key]['source_file']} and {source}")
                selected[key] = dict(
                    experiment_group=group, dataset=dataset, experiment=experiment,
                    experiment_description=DESCRIPTIONS.get(experiment, experiment.replace("_", " ")),
                    backend=backend, run_id=run.name, split=split, evaluation=evaluation,
                    **read_metrics(path, split), source_file=source,
                )
    for split, selected in summaries.items():
        if not selected:
            raise ValueError(f"No {split} metrics found in {results}")
        summaries[split] = sorted(
            selected.values(), key=lambda row: (row["experiment_group"], row["experiment"], row["backend"]),
        )
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parents[2] / "results")
    parser.add_argument("--output-dir", type=Path, help="Write summaries here instead of into the results directory")
    args = parser.parse_args()
    try:
        summaries = collect(args.results_dir)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    output = args.output_dir or args.results_dir
    output.mkdir(parents=True, exist_ok=True)
    for split, rows in summaries.items():
        path = output / f"09_11_{split}_summary.csv"
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(f"{path}: {len(rows)} rows")


if __name__ == "__main__":
    main()
