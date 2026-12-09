# Performance Attribution in pLM-Based Biological Relation Prediction

Kehan Zhu1, Wenbo Zhao1, Yuxuan Zhang1, and Zanxian Xia∗1
1Department of Cell Biology, Central South University, Changsha, China

## Abstract
Pretrained foundation models, including protein language models (pLMs), have demonstrated considerable potential in various biological tasks, including protein structure prediction and biological relation prediction. However, the contribution of learned representations to downstream prediction performance remains incompletely understood. In this study, we investigated three pLM-based benchmark datasets using a general-purpose tabular predictor, endpoint ablation, and endpoint-based statistical priors. We found that general-purpose tabular prediction models achieved strong performance across all three datasets using frozen pLM embeddings. Endpoint ablation further revealed that individual endpoint representations retained varying degrees of predictive information. Notably, statistical priors derived solely from endpoint label distributions provided substantial predictive power. On the MetaESI dataset, a linear classifier using only these statistical features achieved an AUROC of 0.843 and an AP of 0.676 on the holdout test sets. These findings highlight the importance of examining dataset-level information and endpoint-associated signals when interpreting the predictive performance of pLM-based benchmarks.

## 1. Introduction
Pretrained protein language models (pLMs) have demonstrated strong performance across a wide range of biological prediction tasks, with their learned representations increasingly used as inputs to downstream models [1, 2, 6]. For example, ESM, a family of protein language models pretrained on large-scale protein sequence collections using masked language modeling, provides general-purpose representations for such applications [1, 2].

However, downstream predictive performance cannot be attributed solely to the representations provided by pLMs or the specific architectures used for downstream prediction. Dataset-level properties, including endpoint distributions and label-associated patterns, may also contribute to observed performance. Consequently, evaluating downstream architectures without examining these dataset-level signals may lead to incomplete attribution of predictive performance.

In this study, we establish a unified evaluation framework across three pLM-based biological relation prediction benchmarks. Through frozen embedding baselines, endpoint ablation, and endpoint-derived statistical priors, we investigate the contributions of protein representations and dataset-level information to downstream prediction performance. By decoupling these sources of predictive signals, we aim to provide a more transparent basis for evaluating downstream architectures, assessing their actual contributions, and guiding the development of more interpretable predictive models.

## Materials and Methods

### Benchmark datasets

Datasets used in this study were obtained from three previously published studies on pLM-based biological relation prediction: MetaESI, which predicts E3 ligase–substrate ubiquitination relationships [3]; DeepGNHV, which predicts host–virus protein–protein interactions [4]; and SAGEPhos, which predicts kinase–substrate phosphorylation relationships [5].

All three datasets consist of protein pairs associated with binary interaction or functional relationship labels, together with task-specific endpoint annotations. These annotations identify the biological entities involved in each prediction task and provide the basis for endpoint-level analyses performed in this study.

The original datasets were used as the starting point for subsequent preprocessing and evaluation. Dataset-specific filtering, identifier mapping, and exclusion procedures are described in the following section.


### Dataset preprocessing

For MetaESI, five negative pairs involving four unique E3 accession IDs were excluded due to missing protein sequences in the Swiss-Prot lookup. For DeepGNHV, 127 human proteins were unavailable due to PDB file retrieval or parsing failures (115 missing files and 12 parsing failures), resulting in the exclusion of 6,130 protein pairs during VF1 filtering; no viral proteins or additional embeddings were missing. For SAGEPhos, samples involving Q8WZ42 (titin) were excluded because its sequence provided in the dataset did not match the UniProt canonical sequence.


### Data split and cross-validation
Five-fold cross-validation was performed on the training partitions using StratifiedKFold with shuffling enabled and a fixed random seed of 42. The MetaESI dataset was divided into training, validation, and test partitions at a ratio of 0.7/0.1/0.2 using stratified random splitting. The original partition assignments were retained for DeepGNHV (C1Virus) and SAGEPhos after dataset-specific filtering. The C2Virus set of DeepGNHV was used as an additional cold-start test set.

### Frozen embedding baselines

For a given protein sequence $s_i$ and frozen pLM $f_\theta$, the residue-level representation $H_i$ can be expressed as:
$$
H_i=f_{\theta}(s_i) \in \mathbb{R}^{L_i \times d}
$$
where $L_i$ denotes the sequence length and $d$ denotes the embedding dimension.
Mean pooling over the residue dimension yields:
$$
\mathbf{h}_i=\frac{1}{L_i}\sum_{k=1}^{L_i}H_{i,k}
$$
such that $\mathbf{h}_i \in \mathbb{R}^{d}$ is the mean-pooled embedding of protein $s_i$. 

ESM-2 (esm2_t33_650M_UR50D) was used for MetaESI and SAGEPhos, with residue-level representations extracted from layer 33 [2]. ProtT5 (prot_t5_xl_uniref50) was used for DeepGNHV [6]. Protein-level embeddings were generated from full-length protein sequences for MetaESI and SAGEPhos and from PDB-derived sequences for DeepGNHV, without updating the pretrained model parameters.


### Endpoint concatenation and ablation

Protein pairs $(s_i, s_j)$ are represented by concatenating their respective embeddings:
$$
\mathbf{x}_{ij}=\mathbf{h}_i\oplus\mathbf{h}_j
$$

To assess the predictive contribution of individual endpoints, we retained the original samples and labels while selectively excluding endpoint embeddings from the input features. Downstream predictors were trained and evaluated independently for each feature configuration.

For the MetaESI dataset, an additional feature configuration (Full4) was constructed as follows:
$$
\mathbf{x}_{full4}=\mathbf{h}_{E3}\oplus\mathbf{h}_{substrate}\oplus|{\mathbf{h}_{E3}-\mathbf{h}_{substrate}}|\oplus(\mathbf{h}_{E3}\odot\mathbf{h}_{substrate})
$$
where $\oplus$ denotes concatenation, $\odot$ denotes element-wise multiplication, and $|\cdot|$ denotes element-wise absolute value.

For SAGEPhos, embeddings of the 11-mer phosphorylation site sequences were additionally included:
$$
\mathbf{x}_{concat}=\mathbf{h}_{kinase}\oplus\mathbf{h}_{substrate}\oplus\mathbf{h}_{site}
$$
Endpoint ablation was performed by removing one or two of the three embeddings at a time.

### Endpoint frequency
Endpoint frequency and positive label rate were calculated by grouping samples by endpoint identity and computing the sample count and mean binary label within each group.

### Endpoint statistical priors

The statistical priors were built solely from the following information,

a. total endpoint counts:
$$
n(e)=\sum_{k=1}^{N}\mathbb{1}[e_k=e]
$$

b. positive endpoint counts:
$$
n_+(e)=\sum_{k=1}^{N}\mathbb{1}[e_k=e]y_k
$$

c. positive endpoint ratios by Laplace smoothing:
$$
r(e)=\frac{n_+(e)+1}{n(e)+2}
$$

d. unseen endpoint indicator:
$$
u(e)=\mathbb{1}[n(e)=0]
$$

e. positive rate product
$$
p(e_i,e_j)=r(e_i)r(e_j)
$$

f. absolute positive rate difference
$$
d(e_i,e_j)=|r(e_i)-r(e_j)|
$$

g. log-transformed counts product:
$$
c(e_i,e_j)=\log(1+n(e_i))\log(1+n(e_j))
$$

where $N$ denotes the total number of samples in the reference dataset, $e_k$ denotes the endpoint of the corresponding type in the $k$-th sample, and $y_k \in \{0,1\}$ denotes its binary label.

Additionally, we constructed leave-one-out (LOO) statistical priors by excluding the corresponding sample from the reference dataset to assess the sensitivity of downstream prediction to the inclusion of each training sample's own label in its endpoint-derived features.

Pairwise interaction features were subsequently recomputed using the LOO statistics. LOO exclusion was applied only during training feature construction. For all evaluation samples, statistical priors were computed using the complete corresponding training partition as the reference dataset.

For standard statistical priors, the complete corresponding training partition was used as the reference dataset, including the training sample itself.

For SAGEPhos, site-level information was also included in the statistical priors; endpoints were paired up according to the above rules and then concatenated. 


### Cold-start evaluation

We reconstructed the cross-validation folds using StratifiedGroupKFold with five splits, grouping samples by their endpoint identities while approximately preserving the overall label distribution. For each selected endpoint type, all samples sharing the same endpoint identity were assigned to the same fold, ensuring that no endpoint of that type appeared in both the training and evaluation partitions. Shuffling was enabled with a fixed random seed of 42.


### Downstream predictors

Two general-purpose downstream predictors were used across the experiments: AutoGluon TabularPredictor [7] and logistic regression implemented in scikit-learn [8].

Table 1. Configuration of downstream predictors.

| Configuration | AutoGluon | Logistic Regression |
|---|---|---|
| Framework | AutoGluon Tabular | scikit-learn |
| Task | Binary classification | Binary classification |
| Feature standardization | Model-specific | StandardScaler |
| Training preset | medium_quality | - |
| Model selection metric | AUROC | - |
| Training objective | Model-specific | Logistic loss with regularization |
| Candidate models | LR, RF, GBM, XGB, NN_TORCH | LR |
| Class weighting | Not explicitly specified | balanced |
| Maximum iterations | Model-specific | 1000 |
| Hyperparameters | Default, except RF criterion | Default, except specified parameters |
| RF splitting criterion | Entropy | - |
| Prediction output | Positive-class probability | Positive-class probability |

For final model fitting, the validation partition was provided to AutoGluon as tuning data, whereas logistic regression was fitted using the training partition alone.


### Evaluation metrics and statistical analysis
Predictive performance was evaluated using the area under the receiver operating characteristic curve (AUROC) and average precision (AP) as the primary metrics. Additional metrics included accuracy, balanced accuracy, precision, recall, specificity, F1 score, and Matthews correlation coefficient (MCC). Confusion matrix counts (TP, FP, TN, and FN) were also recorded.

A classification threshold of 0.5 was used to compute threshold-dependent metrics.

Cross-validation results were summarized as the mean and standard deviation across folds.


## Results

### Frozen pLM baselines

The predictive performance of frozen pLM embeddings on these datasets was evaluated using a general tabular predictor and logistic regression. 

![Fig. 1. Frozen pLM baselines](./figures/fig1.svg)

**Fig. 1. Frozen pLM baselines.** Top: (a) MetaESI and (b) DeepGNHV. Bottom: (c) SAGEPhos. Full-input, endpoint-only, and endpoint-combination AutoGluon and sklearn bars show holdout-test AUROC and AP. Training cross-validation mean ± sample SD is reported separately in Table S2. DeepGNHV uses frozen ProtT5; MetaESI and SAGEPhos use frozen ESM-2. Dashed lines show original-paper values (Table S3) under their own protocols, not matched controls. Published DeepGNHV trapezoidal AUPRC is not the AP shown by the bars. Cold-start results are shown in Fig. S1.

We built a simple framework using embeddings generated by frozen protein language models (pLMs) as input features for biological relation prediction across multiple datasets. The framework concatenates the embeddings of two endpoints and feeds them into a general-purpose tabular predictor, AutoGluon. Its backend can also be replaced with logistic regression as a simpler baseline.

The framework was applied to the three datasets, and we found that it achieved strong performance by simply concatenating frozen protein-level pLM embeddings. For MetaESI, the concatenated input of E3 and substrate embeddings achieved AUROC/AP of 0.838/0.691. Additionally, the full4 input with interaction features achieved 0.828/0.699. The same framework which concatenates endpoints was also applied to DeepGNHV and SAGEPhos, yielding AUROC/AP of 0.944/0.777 and 0.908/0.902, respectively (Fig. 1b,c).

Notably, even a simple logistic regression model achieved non-trivial predictive performance using only concatenated endpoint-derived embeddings, reaching an AUROC/AP of 0.769/0.551 on MetaESI, and 0.766/0.568 by using full4 input. These results suggest that the predictive performance of pLM-based benchmarks may be partially attributed to dataset-level information rather than solely to the contribution of downstream architectures. 

### Endpoint ablation

To assess the contribution of individual endpoints, we selectively removed endpoint embeddings from the input features. On the MetaESI holdout test, the framework reached AUROC/AP of 0.711/0.454 with E3-only input and 0.538/0.348 with substrate-only input. On SAGEPhos, the same framework reached AUROC/AP of 0.887/0.879 with Kinase+Site input and 0.799/0.797 with Kinase+Substrate input. 

However, single endpoint input was insufficient to achieve strong predictive performance on DeepGNHV, with AUROC/AP of 0.546/0.135 with human-only input and 0.705/0.218 with virus-only input. 

These results suggest that predictive performance on pLM-based benchmarks does not necessarily reflect the learning of relationships between endpoints, raising the question of what information the downstream models actually learn.

### Endpoint label priors

We first examined the frequency and positive label rate of individual endpoints across the three datasets (Fig. 2a–c). Despite the overall class proportions, substantial heterogeneity in endpoint-specific positive rates was observed across all three datasets. In MetaESI, the positive rates of high-frequency E3 endpoints were concentrated around 0.5, whereas DeepGNHV exhibited a distinct association between endpoint frequency and positive rate. Even in the globally balanced SAGEPhos dataset, considerable variation in endpoint-specific positive rates remained.

![Fig. 2. Endpoint statistics and prior performance](./figures/fig2.svg)

**Fig. 2. Endpoint statistics and prior performance.** Left (a–c): endpoint frequency and positive label rate for MetaESI, DeepGNHV, and SAGEPhos, respectively. The DeepGNHV statistics use the full input pair table (342,551 pairs) before embedding filtering. Right (d–f): holdout-test AUROC and AP for endpoint priors, Prior-LOO, and the embedding reference, in the same dataset order. Both priors use training labels only to compute test features; LOO changes only training feature construction.

We hypothesized that the model performance may be partially attributed to the statistical properties of the endpoint labels. To test this hypothesis, we constructed endpoint-derived statistical features as the input to the same framework. (See Methods for details.) 

The performance of the statistical priors was evaluated on the holdout test partitions. On MetaESI, the statistical priors achieved AUROC/AP of 0.858/0.699, outperforming the same framework using concatenated frozen pLM embeddings. On DeepGNHV and SAGEPhos, the priors achieved AUROC/AP of 0.832/0.409 and 0.725/0.722, respectively (Fig. 2d–f).

We also performed LOO feature construction to assess the sensitivity of the statistical priors to the inclusion of each training sample's own label in its endpoint-derived features (Fig. 2d–f).

Across all three datasets, endpoint-derived statistical features alone provided substantial predictive power, even when the contribution of each training sample's own label was excluded through LOO feature construction. 

## Discussion

pLMs have been widely used as feature extractors for downstream prediction tasks, but the contributions of individual components within pLM-based prediction pipelines remain incompletely understood. In this study, we investigated endpoint-level information and dataset-level properties that may contribute to predictive performance. Recent studies have highlighted several challenges in the evaluation of pLM-based protein–protein interaction predictors, including information leakage from pretrained pLMs [9] and the exploitation of taxonomic information [10]. These findings, together with our observations across three biological relation prediction benchmarks, highlight the importance of investigating the sources of predictive information within pLM-based prediction pipelines. However, many questions remain open. For example, how can benchmark datasets be constructed to account for endpoint-level imbalance while ensuring model generalizability to unseen endpoints? When such imbalance is unavoidable, how can sensitivity analyses be designed to assess the dependence of predictive performance on dataset-level statistical properties?

Our framework provides a general machine learning approach for downstream prediction using pLM embeddings across different datasets, and it was not designed to rigorously audit individual models or datasets. However, claims regarding architectural effectiveness and model interpretability should be supported by appropriate baselines, systematic dataset analysis, and ablation studies at both the architectural and dataset levels.

Future research may investigate how predictive information encoded in frozen pLM embeddings contributes to downstream tasks, potentially providing insights into the interpretability of upstream pLMs.

## Code and data availability
The code and data used in this study are available at [github.com/Alvorika/esm-research](https://github.com/Alvorika/esm_research).

## References

[1] Rives, A., et al. (2021). Biological structure and function emerge from scaling unsupervised learning to 250 million protein sequences. *Proceedings of the National Academy of Sciences*, 118(15), e2016239118. https://doi.org/10.1073/pnas.2016239118
[2] Lin, Z., et al. (2023). Evolutionary-scale prediction of atomic-level protein structure with a language model. *Science*, 379(6637), 1123–1130. https://doi.org/10.1126/science.ade2574
[3] Li, D., Zhang, Y., Liu, Y., et al. (2026). Interpretable deep learning framework for mapping E3–substrate binding interfaces. *Nature Communications*, 17, 6671. https://doi.org/10.1038/s41467-026-73143-8
[4] Jiang, L., et al. (2025). Graph neural network integrated with pretrained protein language model for predicting human–virus protein–protein interactions. *Briefings in Bioinformatics*, 26(5), bbaf461. https://doi.org/10.1093/bib/bbaf461
[5] Zhang, J., Cao, H., Gao, Z., Wang, X., & Gu, C. (2025). SAGEPhos: Sage bio-coupled and augmented fusion for phosphorylation site detection. *International Conference on Learning Representations (ICLR)*. https://openreview.net/forum?id=hLwcNSFhC2
[6] Elnaggar, A., et al. (2022). ProtTrans: Toward understanding the language of life through self-supervised learning. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 44(10), 7112–7127. https://doi.org/10.1109/TPAMI.2021.3095381
[7] Erickson, N., Mueller, J., Shirkov, A., Zhang, H., Larroy, P., Li, M., & Smola, A. (2020). AutoGluon-Tabular: Robust and accurate AutoML for structured data. *arXiv preprint arXiv:2003.06505*. https://doi.org/10.48550/arXiv.2003.06505
[8] Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830. https://www.jmlr.org/papers/v12/pedregosa11a.html
[9] Szymborski, J., & Emad, A. (2026). A flaw in using pretrained protein language models in protein–protein interaction inference models. *Nature Machine Intelligence*, 8, 197–208. https://doi.org/10.1038/s42256-025-01176-7
[10] Hallee, L., Peleg, T., Rafailidis, N., & Gleghorn, J. P. (2026). Protein language models are accidental taxonomists. *BMC Bioinformatics*, 27, 188. https://doi.org/10.1186/s12859-026-06491-3