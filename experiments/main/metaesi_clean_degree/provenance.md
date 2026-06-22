# MetaESI Degree-Only Clean Rerun Provenance

- Source split: `/workspace/baseline/mvp/outputs/esm2_mean_autogluon_2026-06-09/split_assignments.csv`
- Existing MetaESI row split was reused exactly; no rows, labels, or outer split assignments were changed.
- No embeddings were regenerated and no AutoGluon HPO was run.
- Training-row degree features exclude self-label information.
  - `leave_one_edge_out`: each training row is excluded from its own endpoint counts/rates.
  - `inner_oof`: outer training rows use 5-fold stratified inner out-of-fold endpoint statistics with seed 42.
- Valid/test endpoint-frequency features are computed from outer training rows only.
- The original run also emitted a legacy descriptive chance-adjusted relative AUPRC using full-input frozen baseline AUPRC = 0.714. That derived ratio is not used for manuscript claims and is omitted from public result tables.
