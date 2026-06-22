# Unresolved Questions and Interpretation Risks

## Decisions Needed

1. **Figure 1 DeepGNHV selection rule:** use ProtT5 full4 for pre-specified full4 consistency, or concat_hv if the caption says strongest two-endpoint full-input baseline.
2. **Figure 2 MetaESI degree-only primary point:** recommended main point is `inner_oof LogisticRegression`; `leave_one_edge_out LogisticRegression` and HGB variants should be sensitivity/supplement.
3. **MetaESI clean feature names:** current clean `feature_manifest.csv` uses `e3_total_count`, `e3_positive_count`, and `e3_smoothed_positive_rate` rather than the prompt's older `e3_train_count`, `e3_train_pos_count`, and `e3_train_pos_rate` names. Semantics are equivalent for outer-train-derived features, but manuscript text should use one naming convention.

## Superseded or Archived Results

- `metaesi_degree_only_row_LogisticRegression`: AUROC 0.635969776292717, AUPRC 0.4724068892928309 from `${WORKSPACE_ROOT}/baseline/mvp/outputs/stage1_clean_completion/metaesi_degree_only/metrics.csv`. Mark as archive/superseded.
- `metaesi_degree_only_row_HistGradientBoosting_fixed`: AUROC 0.6217724832480583, AUPRC 0.4699055439195805 from `${WORKSPACE_ROOT}/baseline/mvp/outputs/stage1_clean_completion/metaesi_degree_only/metrics.csv`. Mark as archive/superseded.

## Why Old and New MetaESI Degree-Only Results Differ

- The older protocol used raw train-derived counts/rates and may have included each training row's own label in training-row features.
- The clean protocol changes two things at once: training-row self-label exclusion and smoothed positive rates `(positive_count + 1) / (total_count + 2)`, with explicit LOO and inner-OOF variants.
- The new LR result is higher, so the old lower AUPRC was not an inflation artifact. The likely explanation is feature-definition and smoothing differences plus model sensitivity to the degree-rate representation. A strict one-factor attribution would require an additional ablation, but that is not needed for the current source synchronization.

## Missing Controls

- MetaESI / single-endpoint cold diagnostics: partial - available but not hard-negative or family-aware
- MetaESI / hard/matched negatives: todo - not established in current repository artifacts
- MetaESI / family/homology-aware split: todo - not established in current repository artifacts
- DeepGNHV / hard/matched negatives: todo - not established in current repository artifacts
- DeepGNHV / family/homology-aware split: todo - not established in current repository artifacts
- SAGEPhos / kinase/substrate/site cold: todo - not established in current repository artifacts
- SAGEPhos / family/homology-aware split: todo - not established in current repository artifacts
- SAGEPhos / hard/matched negatives: todo - not established in current repository artifacts

## Interpretation Risks

- Do not call cold endpoint diagnostics hard-negative, matched-negative, family-aware, or homology-aware evaluations.
- Do not treat label-shuffle sanity controls as proof of absence of leakage.
- Do not merge MetaESI AutoGluon full4/endpoint, clean degree-only, and GARD/random LightGBM blocks into a single architecture-contribution chain.
- Degree/database-prior signal may reflect biology, database coverage, experimental attention, repeated endpoints, negative construction, or label construction. These are not mutually exclusive.
