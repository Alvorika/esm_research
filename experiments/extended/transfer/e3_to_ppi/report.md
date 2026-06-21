# E3-substrate predictor transfer to DeepGNHV PPI labels

This is a small external-set sanity check, not a biological validation of DeepGNHV labels.

## Definitions

- External labels: DeepGNHV VF1 catalog positive/negative labels, treated only as generic PPI benchmark labels.
- E3 set: proteins appearing in MetaESI `E3` column.
- UPS proxy set: proteins appearing in MetaESI `E3` or `SUB` columns.
- Direction asymmetry: score(original protein1, protein2) versus score(reversed protein2, protein1); counted only when exactly one endpoint is in the MetaESI E3 set.

## Outputs

- `results_tables/e3_to_ppi_transfer_metrics.csv`
- `predictions/*.csv`
- `figures/roc_*.png` and `figures/prc_*.png`

## Metrics

```text
                model external_dataset  n_pairs  input_pair_rows  ppi_label_available  AUROC_on_PPI_label  AUPR_on_PPI_label  median_score_PPI_pos  median_score_PPI_neg  positive_call_rate_at_E3_F1_threshold  positive_call_rate_at_E3_95spec_threshold  top1pct_E3_enrichment  top1pct_UPS_enrichment  E3_direction_accuracy  E3_F1_threshold  E3_95spec_threshold
       e3sub_lr_full4          C2Virus        0          67507.0                False                 NaN                NaN                   NaN                   NaN                                    NaN                                        NaN                    NaN                     NaN                    NaN              NaN                  NaN
       e3sub_lr_full4             Test    40533              NaN                 True            0.503867           0.091033          1.464538e-10          1.215353e-10                               0.102928                                   0.012212               6.588732                1.767099               0.933375         0.011060             0.999990
       e3sub_lr_full4          C1Virus    40522              NaN                 True            0.500679           0.090351          1.087586e-10          1.440240e-10                               0.104462                                   0.012216               6.497560                1.497559               0.930872         0.011060             0.999990
       e3sub_lr_full4 VF1_external_all    81055              NaN                 True            0.502271           0.090624          1.256317e-10          1.314759e-10                               0.103695                                   0.012214               6.487797                1.630305               0.932165         0.011060             0.999990
e3sub_autogluon_full4          C2Virus        0          67507.0                False                 NaN                NaN                   NaN                   NaN                                    NaN                                        NaN                    NaN                     NaN                    NaN              NaN                  NaN
e3sub_autogluon_full4             Test    40533              NaN                 True            0.508769           0.092250          8.732405e-02          8.693930e-02                               0.008635                                   0.000419              23.405686                4.545709               0.959145         0.377221             0.583698
e3sub_autogluon_full4          C1Virus    40522              NaN                 True            0.499373           0.090436          8.640215e-02          8.746846e-02                               0.008810                                   0.000296              24.315611                4.580768               0.963087         0.377221             0.583698
e3sub_autogluon_full4 VF1_external_all    81055              NaN                 True            0.504078           0.091240          8.686273e-02          8.722901e-02                               0.008722                                   0.000358              23.875093                4.568573               0.961052         0.377221             0.583698
```
