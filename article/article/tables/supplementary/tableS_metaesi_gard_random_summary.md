# MetaESI GARD/random selector-control summary across row, E3-cold, and SUB-cold settings

| split    | auroc_mean | auprc_mean | model              | selector_mode             | auroc_std | auprc_std | n_random_seeds | n_runs_or_folds | accuracy_mean | balanced_accuracy_mean | f1_mean | mcc_mean |
| -------- | ---------- | ---------- | ------------------ | ------------------------- | --------- | --------- | -------------- | --------------- | ------------- | ---------------------- | ------- | -------- |
| E3-cold  | 0.7810     | 0.6173     | LightGBM_fixed     | GARD-selected             | 0.0256    | 0.0378    | 1              | 5               | 0.7075        | 0.5878                 | 0.3348  | 0.2588   |
| E3-cold  | 0.7790     | 0.6167     | LightGBM_fixed     | random both endpoints     | 0.0237    | 0.0449    | 5              | 25              | 0.7131        | 0.5876                 | 0.3265  | 0.2769   |
| E3-cold  | 0.7777     | 0.6166     | LightGBM_fixed     | random E3 endpoint        | 0.0242    | 0.0338    | 5              | 25              | 0.7128        | 0.5892                 | 0.3330  | 0.2769   |
| E3-cold  | 0.7787     | 0.6154     | LightGBM_fixed     | random substrate endpoint | 0.0226    | 0.0390    | 5              | 25              | 0.7120        | 0.5899                 | 0.3362  | 0.2730   |
| E3-cold  | 0.7208     | 0.5021     | LogisticRegression | GARD-selected             | 0.0232    | 0.0276    | 1              | 5               | 0.6827        | 0.6472                 | 0.5307  | 0.2912   |
| E3-cold  | 0.7320     | 0.5190     | LogisticRegression | random both endpoints     | 0.0220    | 0.0308    | 5              | 25              | 0.6957        | 0.6565                 | 0.5381  | 0.3121   |
| E3-cold  | 0.7149     | 0.5014     | LogisticRegression | random E3 endpoint        | 0.0226    | 0.0290    | 5              | 25              | 0.6875        | 0.6445                 | 0.5207  | 0.2897   |
| E3-cold  | 0.7293     | 0.5150     | LogisticRegression | random substrate endpoint | 0.0187    | 0.0273    | 5              | 25              | 0.6901        | 0.6545                 | 0.5383  | 0.3055   |
| SUB-cold | 0.8002     | 0.6428     | LightGBM_fixed     | GARD-selected             | 0.0098    | 0.0174    | 1              | 5               | 0.7321        | 0.6523                 | 0.5061  | 0.3525   |
| SUB-cold | 0.8024     | 0.6447     | LightGBM_fixed     | random both endpoints     | 0.0143    | 0.0210    | 5              | 25              | 0.7363        | 0.6523                 | 0.5021  | 0.3606   |
| SUB-cold | 0.8018     | 0.6458     | LightGBM_fixed     | random E3 endpoint        | 0.0102    | 0.0191    | 5              | 25              | 0.7370        | 0.6577                 | 0.5146  | 0.3652   |
| SUB-cold | 0.7997     | 0.6375     | LightGBM_fixed     | random substrate endpoint | 0.0136    | 0.0197    | 5              | 25              | 0.7340        | 0.6507                 | 0.5003  | 0.3552   |
| SUB-cold | 0.7348     | 0.5084     | LogisticRegression | GARD-selected             | 0.0140    | 0.0119    | 1              | 5               | 0.6878        | 0.6526                 | 0.5385  | 0.3030   |
| SUB-cold | 0.7319     | 0.5150     | LogisticRegression | random both endpoints     | 0.0130    | 0.0185    | 5              | 25              | 0.6870        | 0.6509                 | 0.5353  | 0.3001   |
| SUB-cold | 0.7345     | 0.5134     | LogisticRegression | random E3 endpoint        | 0.0087    | 0.0151    | 5              | 25              | 0.6884        | 0.6571                 | 0.5460  | 0.3097   |
| SUB-cold | 0.7317     | 0.5144     | LogisticRegression | random substrate endpoint | 0.0108    | 0.0195    | 5              | 25              | 0.6842        | 0.6458                 | 0.5277  | 0.2910   |
| row      | 0.8189     | 0.6825     | LightGBM_fixed     | GARD-selected             | 0.0068    | 0.0112    | 1              | 5               | 0.7541        | 0.6889                 | 0.5721  | 0.4162   |
| row      | 0.8230     | 0.6843     | LightGBM_fixed     | random both endpoints     | 0.0104    | 0.0153    | 10             | 50              | 0.7578        | 0.6915                 | 0.5755  | 0.4245   |
| row      | 0.8196     | 0.6825     | LightGBM_fixed     | random E3 endpoint        | 0.0073    | 0.0114    | 10             | 50              | 0.7560        | 0.6924                 | 0.5782  | 0.4218   |
| row      | 0.8207     | 0.6816     | LightGBM_fixed     | random substrate endpoint | 0.0088    | 0.0148    | 10             | 50              | 0.7552        | 0.6892                 | 0.5721  | 0.4183   |
| row      | 0.7534     | 0.5329     | LogisticRegression | GARD-selected             | 0.0180    | 0.0271    | 1              | 5               | 0.7028        | 0.6787                 | 0.5764  | 0.3495   |
| row      | 0.7556     | 0.5386     | LogisticRegression | random both endpoints     | 0.0125    | 0.0184    | 10             | 50              | 0.7071        | 0.6826                 | 0.5810  | 0.3576   |
| row      | 0.7537     | 0.5347     | LogisticRegression | random E3 endpoint        | 0.0154    | 0.0253    | 10             | 50              | 0.7054        | 0.6802                 | 0.5779  | 0.3533   |
| row      | 0.7581     | 0.5418     | LogisticRegression | random substrate endpoint | 0.0103    | 0.0157    | 10             | 50              | 0.7074        | 0.6831                 | 0.5816  | 0.3583   |
