# Clean Cross-Fitted Prior Rerun Summary

Generated on 2026-06-20 UTC. This summary aggregates the two delegated reruns and standardizes metric column names without overwriting task-level outputs.

## Completion Status

- All required files are present for DeepGNHV and SAGEPhos: `metrics.csv`, `predictions_valid.csv`, `predictions_test.csv`, `feature_manifest.csv`, `split_manifest.csv`, `config.json`, and `provenance.md`.
- Row-level split manifests were refreshed after worker completion; original 3-row split summaries are retained as `split_manifest_summary.csv` in each run directory.

- Self-label exclusion is recorded as passing in all run provenance files.
- No exact pair identity/frequency or sequence/embedding feature is included in these clean prior-control feature sets.

## Test Metrics

| task | run | model | AUROC | AUPRC | prevalence | F1 | MCC | suitability |
|---|---|---|---:|---:|---:|---:|---:|---|
| DeepGNHV | `inner_oof_lr` | LogisticRegression_balanced | 0.7056 | 0.2327 | 0.0909 | 0.2687 | 0.2100 | main-text candidate after provenance review |
| DeepGNHV | `inner_oof_hgb` | HistGradientBoosting_fixed | 0.7947 | 0.4021 | 0.0909 | 0.2993 | 0.2481 | supplementary sensitivity |
| DeepGNHV | `loo_lr` | LogisticRegression_balanced | 0.7017 | 0.2207 | 0.0909 | 0.2981 | 0.2335 | supplementary sensitivity |
| DeepGNHV | `loo_hgb` | HistGradientBoosting_fixed | 0.6403 | 0.2407 | 0.0909 | 0.2893 | 0.2166 | supplementary sensitivity |
| SAGEPhos | `inner_oof_lr` | LogisticRegression_balanced | 0.7044 | 0.7005 | 0.5033 | 0.6746 | 0.3173 | main-text candidate after provenance review |
| SAGEPhos | `inner_oof_hgb` | HistGradientBoosting_fixed | 0.7216 | 0.7183 | 0.5033 | 0.6670 | 0.3262 | supplementary sensitivity |
| SAGEPhos | `loo_lr` | LogisticRegression_balanced | 0.7056 | 0.7023 | 0.5033 | 0.6700 | 0.3225 | supplementary sensitivity |
| SAGEPhos | `loo_hgb` | HistGradientBoosting_fixed | 0.5998 | 0.6166 | 0.5033 | 0.4820 | 0.1608 | supplementary sensitivity |

## Feature Families

- DeepGNHV: human endpoint total count, positive count, smoothed positive rate, unseen indicator; virus endpoint analogues; rate product, rate absolute difference, and log1p endpoint-count product.
- SAGEPhos: kinase, substrate, and exact site-window/11-mer total count, positive count, smoothed positive rate, unseen indicator; pairwise and three-way rate/count interactions. The exact 11-mer family is explicit in `feature_manifest.csv` and should not be renamed as generic degree-only.

## Split and Self-Exclusion Notes

- DeepGNHV worker preserved the raw VF1 catalog rows before embedding-cache filtering: train catalog 192,522 rows split into 173,269 train and 19,253 valid rows with stratified seed 42; test catalog 41,261 rows. This differs from some legacy embedding baselines that skipped proteins missing from a ProtT5 cache.
- SAGEPhos preserved prepared release rows: train 29,375, valid 3,672, test 3,672.
- `inner_oof` uses five stratified folds inside the outer training split. Training-row prior statistics are computed from the other four inner folds.
- `loo` removes the current row before computing that row's endpoint/site-window prior statistics. Validation/test statistics use outer training rows only.

## Legacy Reference

| task | legacy feature | classifier | AUROC | AUPRC | status |
|---|---|---|---:|---:|---|
| DeepGNHV | `degree_only` | autogluon | 0.7546 | 0.4848 | `legacy_self_including_autogluon_hpo` |
| SAGEPhos | `degree_train_priors` | logreg | 0.6871 | 0.6790 | `legacy_train_priors_mixed_protocol` |
| SAGEPhos | `degree_train_priors` | autogluon | 0.7226 | 0.7173 | `legacy_train_priors_mixed_protocol` |

Numerical differences from legacy prior-control results should not be attributed to a single cause without further isolation. Differences include self-exclusion protocol, classifier/HPO removal, row universe in DeepGNHV, and smoothing/feature definitions in SAGEPhos.

## Claim Boundary

- Suitable wording: these clean train-derived prior controls quantify endpoint/site-window prior signal under the evaluated splits.
- Avoid wording that implies data leakage, pure memorization, absence of biological learning, model invalidity, or a single causal explanation for changed metrics.
