# Transfer Experiments

Located transfer diagnostic: `${WORKSPACE_ROOT}/baseline/trans_test/e3_to_ppi/`.

The experiment applies trained E3-substrate predictors to DeepGNHV/generic PPI label sets and reports ROC/PRC, positive-call rates, top-k E3/UPS enrichment, and direction asymmetry. It is preserved under `experiments/extended/transfer/e3_to_ppi/` and `results/extended/transfer/`.

Manuscript role: extended/inconclusive diagnostic only. The external PPI labels do not represent true E3-substrate positives/negatives, so these results should not be elevated into the main claims without a separate protocol decision.
