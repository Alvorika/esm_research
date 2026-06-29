# inner_oof_hgb Provenance

- DeepGNHV directory: `${WORKSPACE_ROOT}/DeepGNHV`
- Catalog loader: `${WORKSPACE_ROOT}/baseline/deepgnhv/tasks/full4_lightgbm/code/run_full4_lightgbm.py` function `load_pair_catalogs`.
- Endpoint ablation reference inspected: `${WORKSPACE_ROOT}/baseline/deepgnhv/tasks/endpoint_ablation_autogluon/code/run_endpoint_ablation_autogluon.py`.
- Catalog row order: loader appends train positives then train negatives; test positives then test negatives.
- Saved split assignment: not found by pre-run search; used legacy validation split.
- Validation split: `train_test_split(test_size=0.1, stratify=y, random_state=42)` on the outer-train catalog rows.
- Features: endpoint counts and smoothed rates from allowed training labels only; no embeddings, exact pair identity, or exact pair frequency.
- Self-label exclusion verification: PASS. Each training row is scored from endpoint stats built without its entire inner heldout fold.
- Fit seconds: 1.375
