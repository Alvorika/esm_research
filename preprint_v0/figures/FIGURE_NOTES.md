# Results figures: sources and reading guide

From the `handcraft` project root:

```sh
.venv/bin/python preprint_v0/figures/generate_results_figures.py
```

The generator reads archived run metrics under `results/` and prepared pair tables under `data/`, relative to the checkout. It writes standalone SVGs with editable DejaVu Sans text. Use `--out` and `--supplementary-out` to redirect generated artifacts.

**Fig. 1 (`fig1.svg`).** Panels a (MetaESI) and b (DeepGNHV) sit above c (SAGEPhos) and show holdout AUROC and AP. Dashed lines show published reference values under their own protocols.

**Fig. 2 (`fig2.svg`).** The left column (a–c) shows endpoint frequency and positive rate; the right column (d–f) shows holdout AUROC and AP for endpoint priors, Prior-LOO, and the embedding reference, in the same dataset order. The DeepGNHV descriptive panels use the pair table before embedding filtering. `../supplementary/figure_endpoint_statistics.csv` records the descriptive statistics without endpoint identifiers.

**Fig. S1 (`../supplementary/figs1.svg`).** Panel a compares MetaESI warm pair-stratified and endpoint-grouped training CV (five-fold mean ± sample SD). Panel b compares DeepGNHV warm and cold holdouts. There is no internal SAGEPhos cold run.

Tables [S1](../supplementary/figure_performance_data.csv) and [S2](../supplementary/train_cv_mean_sd.csv) record plotted scores and training CV, respectively. [Table S3](../supplementary/original_baseline_metrics.csv) contains the published reference values, including those not plotted.
