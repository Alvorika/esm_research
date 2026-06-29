# SAGEPhos Clean Cross-Fitted Priors Provenance

- Prepared rows: `${WORKSPACE_ROOT}/baseline/sagephos/outputs/prepared/prepared_rows.parquet`
- Feature label: `cross_fitted_kinase_substrate_sitewindow_priors`
- Prediction unit: kinase-substrate-site/window.
- Split handling: original `sample_id` and `split` columns from prepared rows were used directly; no row-order inference was used.
- Train-derived priors: valid/test features use complete outer train only.
- Variant: `inner_oof`
- Model: `hgb`
- Excluded feature classes: embeddings, AutoGluon/HPO, exact kinase-substrate pair identity/frequency.
- Explicit exact 11-mer priors: `sitewindow_11mer_total_count`, `sitewindow_11mer_positive_count`, `sitewindow_11mer_smoothed_positive_rate`, `sitewindow_11mer_unseen`.
- Self-label exclusion verification: PASS
- Inner stratified fold counts, seed 42: `{"0": 5875, "1": 5875, "2": 5875, "3": 5875, "4": 5875}`

## Self-Exclusion Checks

- kinase/kin_id: total_exclusion=PASS, positive_exclusion=PASS
- substrate/sub_id: total_exclusion=PASS, positive_exclusion=PASS
- sitewindow_11mer/11_mer: total_exclusion=PASS, positive_exclusion=PASS

## Row Counts

- train: 29375 rows, 14672 positives, 14703 negatives
- valid: 3672 rows, 1840 positives, 1832 negatives
- test: 3672 rows, 1848 positives, 1824 negatives
