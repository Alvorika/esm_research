# Supplementary Information
Performance Attribution in pLM-Based Biological Relation Prediction
Kehan Zhu, Wenbo Zhao, Yuxuan Zhang, and Zanxian Xia
## Supplementary Methods

The Python environment can be reproduced using `uv sync --locked` with the provided `pyproject.toml` and `uv.lock` files. As this project is still under active development, users should check the dependency requirements before running experiments from newer versions of the repository.

For implementation details, data preparation, experimental configurations, and reproduction instructions, please refer to the accompanying repository.

## Supplementary Figures

![Fig. S1. Cold-start evaluation](./supplementary/figs1.svg)

**Fig. S1. Cold-start evaluation.** (a) MetaESI: warm pair-stratified CV and E3-/SUB-grouped CV on the training partition (five-fold mean ± sample SD; no cold holdout). (b) DeepGNHV: filtered VF1 C1Virus and C2Virus holdout tests using the same AutoGluon concat model. There was no internal SAGEPhos cold-start run. Published results are tabulated in Table S3 rather than plotted.

## Supplementary Tables
[Table S1 Figure performance](./supplementary/figure_performance_data.csv)
[Table S2 Training CV](./supplementary/train_cv_mean_sd.csv)
[Table S3 Original Paper](./supplementary/original_baseline_metrics.csv)