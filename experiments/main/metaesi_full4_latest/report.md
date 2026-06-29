# ESM2 Mean-Pooled AutoGluon MVP

## Setup
- Dataset: `${WORKSPACE_ROOT}/MetaESI/data/human/dataset/dataset.csv`
- Embedding dir: `${WORKSPACE_ROOT}/MetaESI/data/human/esm2`
- Output dir: `${WORKSPACE_ROOT}/baseline/mvp/outputs/esm2_mean_autogluon_2026-06-09-rerun`
- Seed: `666`
- Workspace free at start: 75.50 GiB
- Elapsed: 2586.7 seconds

## Feature Design
- Protein vector: mean pooling over frozen ESM2 layer-33 residue embeddings.
- Pair vector: `[E3, SUB, abs(E3-SUB), E3*SUB]`.
- No GARD, contact maps, GAT, Transformer, interface decoder, or meta-learning.

## Dataset
- Expanded pairs: 7905
- Positives: 2635
- Negatives: 5270
- Train/valid/test: 5533/791/1581

## AutoGluon
- Status: trained

## Metrics

### logistic_regression / train
- AUROC: 1.0
- AUPRC: 1.0
- Accuracy: 1.0
- Balanced accuracy: 1.0
- F1: 1.0
- MCC: 1.0
- Confusion matrix [[TN, FP], [FN, TP]]: [[3689, 0], [0, 1844]]

### logistic_regression / valid
- AUROC: 0.7677318728077741
- AUPRC: 0.5455833468524695
- Accuracy: 0.7104930467762326
- Balanced accuracy: 0.6948313782991202
- F1: 0.5989492119089317
- MCC: 0.3770546499616011
- Confusion matrix [[TN, FP], [FN, TP]]: [[391, 136], [93, 171]]

### logistic_regression / test
- AUROC: 0.7618379787490683
- AUPRC: 0.5718745155013861
- Accuracy: 0.7179000632511069
- Balanced accuracy: 0.6935483870967742
- F1: 0.5945454545454546
- MCC: 0.3796099508500048
- Confusion matrix [[TN, FP], [FN, TP]]: [[808, 246], [200, 327]]

### autogluon / train
- AUROC: 1.0
- AUPRC: 1.0
- Accuracy: 1.0
- Balanced accuracy: 1.0
- F1: 1.0
- MCC: 1.0
- Confusion matrix [[TN, FP], [FN, TP]]: [[3689, 0], [0, 1844]]

### autogluon / valid
- AUROC: 0.8142645621298373
- AUPRC: 0.6980972769759358
- Accuracy: 0.7661188369152971
- Balanced accuracy: 0.7006605428094992
- F1: 0.5898004434589801
- MCC: 0.44541001395178936
- Confusion matrix [[TN, FP], [FN, TP]]: [[473, 54], [131, 133]]

### autogluon / test
- AUROC: 0.8266007510918916
- AUPRC: 0.7031101021479171
- Accuracy: 0.7596457938013915
- Balanced accuracy: 0.683111954459203
- F1: 0.5571095571095571
- MCC: 0.4243295760654294
- Confusion matrix [[TN, FP], [FN, TP]]: [[962, 92], [288, 239]]
