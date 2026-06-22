# MetaESI Clean Degree-Only Verification Note

- Metrics source: `${WORKSPACE_ROOT}/baseline/mvp/outputs/metaesi_degree_only_clean/metrics.csv`
- Config: `${WORKSPACE_ROOT}/baseline/mvp/outputs/metaesi_degree_only_clean/config.json`
- Feature manifest: `${WORKSPACE_ROOT}/baseline/mvp/outputs/metaesi_degree_only_clean/feature_manifest.csv`
- Split manifest: `${WORKSPACE_ROOT}/baseline/mvp/outputs/metaesi_degree_only_clean/split_manifest.csv`

Repository-verified points:

- The output directory contains `metrics.csv`, `feature_manifest.csv`, `split_manifest.csv`, `config.json`, `provenance.md`, valid/test predictions, and per-model/per-variant metric JSON files.
- `config.json` states that `leave_one_edge_out` excludes the current training row from endpoint counts and positive counts.
- `config.json` states that `inner_oof` uses 5 stratified inner folds with seed 42, with each held-in row receiving endpoint counts from other inner folds.
- `provenance.md` explicitly states that training-row degree features exclude self-label information.
- Validation and test features use outer training rows only.

Caveat:

- Clean feature names differ from the legacy expected names; see `metaesi_clean_degree_feature_aliases.csv`.
