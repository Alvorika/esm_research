# Random count-matched ESM2 pooling baseline

Residue-level ESM2 layer-33 embeddings were randomly sampled before mean pooling.
The sampled residue count matches the corresponding v6 GARD-selected count per protein and role.
Evaluation uses the requested split/seed plan.

- Pairs: 7905 (2635 positive, 5270 negative)
- Proteins: 4361
- Splits: row, E3-cold, SUB-cold
- Modes: random_e3, random_sub, random_both
- Row random seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
- Cold random seeds: [0, 1, 2, 3, 4]

## Metrics Summary

```text
       mode    split              model  random_seeds  folds  auroc_mean  auroc_std  auprc_mean  auprc_std  accuracy_mean  balanced_accuracy_mean  f1_mean  mcc_mean
random_both      row     LightGBM_fixed            10     50    0.823001   0.010373    0.684321   0.015291       0.757824                0.691537 0.575456  0.424537
random_both SUB-cold     LightGBM_fixed             5     25    0.802429   0.014332    0.644685   0.020982       0.736275                0.652251 0.502072  0.360600
random_both  E3-cold     LightGBM_fixed             5     25    0.778961   0.023745    0.616717   0.044914       0.713057                0.587590 0.326541  0.276941
random_both      row LogisticRegression            10     50    0.755593   0.012520    0.538552   0.018449       0.707071                0.682609 0.580963  0.357571
random_both  E3-cold LogisticRegression             5     25    0.732031   0.022045    0.518969   0.030765       0.695701                0.656537 0.538143  0.312144
random_both SUB-cold LogisticRegression             5     25    0.731930   0.012956    0.514968   0.018467       0.686987                0.650900 0.535260  0.300126
  random_e3      row     LightGBM_fixed            10     50    0.819588   0.007256    0.682525   0.011433       0.755952                0.692448 0.578190  0.421789
  random_e3 SUB-cold     LightGBM_fixed             5     25    0.801807   0.010192    0.645778   0.019128       0.736984                0.657675 0.514584  0.365159
  random_e3  E3-cold     LightGBM_fixed             5     25    0.777683   0.024161    0.616575   0.033826       0.712761                0.589169 0.332959  0.276889
  random_e3      row LogisticRegression            10     50    0.753733   0.015379    0.534721   0.025258       0.705364                0.680237 0.577949  0.353251
  random_e3 SUB-cold LogisticRegression             5     25    0.734507   0.008719    0.513436   0.015053       0.688360                0.657131 0.546010  0.309683
  random_e3  E3-cold LogisticRegression             5     25    0.714877   0.022555    0.501380   0.029033       0.687455                0.644493 0.520715  0.289655
 random_sub      row     LightGBM_fixed            10     50    0.820684   0.008777    0.681554   0.014763       0.755193                0.689175 0.572082  0.418343
 random_sub SUB-cold     LightGBM_fixed             5     25    0.799704   0.013576    0.637549   0.019738       0.734016                0.650692 0.500328  0.355157
 random_sub  E3-cold     LightGBM_fixed             5     25    0.778669   0.022615    0.615365   0.038982       0.711951                0.589851 0.336161  0.272964
 random_sub      row LogisticRegression            10     50    0.758101   0.010273    0.541789   0.015734       0.707375                0.683065 0.581558  0.358349
 random_sub  E3-cold LogisticRegression             5     25    0.729275   0.018720    0.515027   0.027308       0.690062                0.654508 0.538338  0.305493
 random_sub SUB-cold LogisticRegression             5     25    0.731708   0.010797    0.514356   0.019453       0.684198                0.645824 0.527678  0.290970
```