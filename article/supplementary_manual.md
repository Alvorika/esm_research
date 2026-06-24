# Supplementary Materials

This supplementary file documents the source-backed methods, sensitivity analyses, diagnostics, figures, and tables supporting the study. It is descriptive by design; the main manuscript provides the primary framing and interpretation.

Unless stated otherwise, AUROC and AUPRC are evaluated on the task-specific held-out test rows. AUPRC should be interpreted relative to the positive prevalence of the evaluated test set. Results from different tasks, row populations, feature spaces, or downstream learners are not treated as directly comparable contribution estimates.

## Supplementary Methods

### Supplementary Note 1. Construction of self-label-excluding train-derived prior controls

The clean MetaESI endpoint-prior control used no protein sequence embeddings or explicit pair-identity features. Its features comprised E3 and substrate occurrence counts, positive counts, Laplace-smoothed empirical positive rates, unseen-endpoint indicators, and simple cross-endpoint interactions. Laplace-smoothed empirical endpoint positive rates were calculated as

$$
\frac{n_{\mathrm{positive}}+1}{n_{\mathrm{total}}+2}.
$$

Two training-row label-exclusion procedures were evaluated. In the primary inner out-of-fold construction, outer-training rows were divided into five stratified inner folds, and each training row received endpoint statistics estimated from the remaining inner folds. In the leave-one-edge-out construction, the current training row was excluded when computing its endpoint statistics. Validation and test features were derived only from the corresponding outer-training rows.

The primary MetaESI prior-control result used LogisticRegression with balanced class weighting. Fixed HistGradientBoosting and leave-one-edge-out LogisticRegression were evaluated as sensitivity analyses. DeepGNHV and SAGEPhos prior diagnostics were constructed analogously using cross-fitted training-derived features. DeepGNHV priors used human and virus endpoint statistics, whereas SAGEPhos priors included kinase, substrate, and exact local site-window statistics. Accordingly, the SAGEPhos controls quantify site-window-inclusive prior signal rather than generic degree alone.

An archived MetaESI experiment output contains a chance-adjusted relative-AUPRC field calculated against an older full-input reference. This derived ratio is deprecated, omitted from current release tables, and not used in figures or claims.

### Supplementary Note 2. Restriction-matched MetaESI GARD selector controls

The MetaESI selector-control analysis evaluated a fixed frozen-token pooling pipeline rather than the complete MetaESI architecture. Frozen ESM2 token representations were pooled over either GARD-selected positions or count-matched random positions. Pair features were constructed from the two pooled endpoint representations, their element-wise absolute difference, and their element-wise product. A fixed LightGBM classifier was used for the principal selector-control analyses.

Random controls preserved the number of retained tokens for each protein and endpoint role. In the random-both condition, E3 and substrate positions were randomized separately using their respective GARD-selected counts. In the random-E3 and random-substrate conditions, one endpoint was randomized while the GARD-pooled representation was retained for the other endpoint.

For row-level evaluation, random controls were repeated across 10 random seeds and five folds, yielding 50 seed-fold evaluations per random condition; the GARD-selected condition was evaluated across five folds. For E3-cold and substrate-cold selector diagnostics, random controls were repeated across five random seeds and five folds, yielding 25 seed-fold evaluations per random condition. Reported variability values are source-summary standard deviations. These analyses assess whether selected token identity provides an observed predictive advantage beyond a matched restriction of the frozen representation; they do not establish formal equivalence, evaluate the full MetaESI architecture, or determine the biological relevance of individual GARD-selected regions.

### Supplementary Note 3. Endpoint-cold and train-label-shuffle diagnostics

Endpoint-cold analyses were used as supplementary stress tests for endpoint novelty. In MetaESI, E3-cold and substrate-cold diagnostics were obtained from a saved ESM2 feature-ablation block and are interpreted separately from the current full-input rerun. That block used a holdout-weighted ensemble of LogisticRegression, fixed LightGBM, and a PyTorch multilayer perceptron, with weights selected within each outer-training fold. In DeepGNHV, cold-human, cold-virus, and cold-both evaluations used the two-endpoint frozen representation under matched warm and cold evaluation settings. No kinase-cold, substrate-cold, or site-cold diagnostic was available for SAGEPhos.

These endpoint-cold analyses do not constitute hard-negative, matched-negative, family-aware, homology-aware, or external-cohort evaluation. They assess performance under the available endpoint-novelty splits only.

For train-label-shuffle sanity controls, training labels were randomly permuted while feature matrices, split assignments, and test labels were retained. The resulting AUROC and AUPRC values were used solely to confirm that the evaluated control pipelines lost useful training-label association after shuffling. These diagnostics do not establish the absence of all possible leakage or benchmark-dependence mechanisms.

Detailed source data, configuration files, split manifests, feature manifests, prediction files, and provenance records are available in the accompanying repository.

## Supplementary Figures

### Figure S1. Endpoint-cold diagnostics

![Fig.S1](./figures/supplementary/figS1_endpoint_cold_diagnostics.png)

Endpoint-cold diagnostics for MetaESI and DeepGNHV. Bars show AUROC and AUPRC under the available endpoint-cold evaluation settings. MetaESI includes E3-cold and substrate-cold diagnostics for frozen full-input, two-endpoint, E3-only, and substrate-only ESM2 feature settings derived from a separate feature-ablation block. DeepGNHV includes cold-human, cold-virus, and cold-both evaluation using the two-endpoint frozen representation. These analyses assess endpoint novelty under the available split definitions and are not hard-negative, matched-negative, family-aware, or homology-aware evaluations.

### Figure S2. Train-label-shuffle sanity controls

![Fig.S2](./figures/supplementary/figS2_label_shuffle_sanity.png)

Train-label-shuffle sanity controls across MetaESI, DeepGNHV, and SAGEPhos. Training labels were permuted while feature matrices, split assignments, and test labels were retained. AUROC values returned to approximately 0.5, and AUPRC values tracked the corresponding positive prevalence of each evaluated test set, indicated by dashed lines. These results are pipeline sanity checks and do not establish the absence of all possible forms of leakage or benchmark dependence.

### Figure S3. MetaESI GARD selector and coverage diagnostics

![Fig.S3](./figures/supplementary/figS3_metaesi_gard_selector_coverage.png)

MetaESI GARD selector and coverage diagnostics. Panel A compares whole-protein frozen ESM pooling with GARD-selected frozen pooling across row-level, E3-cold, and substrate-cold settings. Panel B summarizes substrate-side GARD fragmentation through the number of retained fragments per protein and the maximum retained fragment length. Panel C compares GARD-selected pooling with count-matched random pooling across row-level, E3-cold, and substrate-cold settings. Random row-level controls were evaluated across 10 random seeds and five folds; endpoint-cold random controls were evaluated across five random seeds and five folds; GARD-selected pooling was evaluated across five folds. These panels provide selector-control and coverage context for the fixed frozen-pooling analysis and do not evaluate the complete MetaESI architecture.

## Supplementary Tables

### Table S1. MetaESI clean endpoint-prior sensitivity variants

![Table.S1](./tables/supplementary/tableS_metaesi_clean_degree_variants.csv)

MetaESI self-label-excluding endpoint-prior sensitivity analyses. The table compares inner out-of-fold and leave-one-edge-out feature construction using LogisticRegression and fixed HistGradientBoosting. Features comprise train-derived endpoint counts, positive counts, Laplace-smoothed empirical positive rates, unseen-endpoint indicators, and simple cross-endpoint interactions; no sequence embeddings are used. The primary manuscript result is the inner out-of-fold LogisticRegression model. Remaining rows are sensitivity analyses.

### Table S2. Endpoint-cold diagnostic metrics and split composition

![Table.S2](./tables/supplementary/tableS_cold_endpoint_diagnostics.csv)

Endpoint-cold diagnostic metrics for MetaESI and DeepGNHV. MetaESI rows report E3-cold and substrate-cold diagnostics from a separate ESM2 feature-ablation block. DeepGNHV rows report cold-human, cold-virus, and cold-both evaluation using the two-endpoint frozen representation, together with test-set size and positive prevalence where available. These analyses assess endpoint novelty under the available split definitions and are not hard-negative, matched-negative, family-aware, or homology-aware evaluations.

### Table S3. MetaESI GARD-selected and count-matched random pooling summary

![Table.S3](./tables/supplementary/tableS_metaesi_gard_random_summary.csv)

MetaESI GARD-selected and count-matched random pooling results across row-level, E3-cold, and substrate-cold settings. The table reports mean AUROC, AUPRC, MCC, source-summary standard deviations, selector mode, classifier, random-seed count, and number of fold-level evaluations. GARD-selected pooling uses one fixed selected-region definition evaluated across five folds. Row-level random controls use 10 random seeds across five folds, whereas endpoint-cold random controls use five random seeds across five folds. This table summarizes a fixed frozen-token selector-control pipeline and does not evaluate the complete MetaESI architecture.

## Supplementary Data

### Supplementary Data 1. Complete source-backed performance-attribution metrics

![Supplementary Data 1](./tables/supplementary/tableS_complete_control_metrics.csv)

Complete source-backed performance metrics across all evaluated control conditions. The table includes frozen pLM benchmark references, component-restricted controls, clean train-derived prior controls, selector controls, endpoint-cold diagnostics, and train-label-shuffle sanity controls. Reported fields include task, evidence block, feature set, representation, classifier, split, sample counts where available, class prevalence, AUROC, AUPRC, accuracy, balanced accuracy, F1, MCC, and provenance metadata. Rows designated as main-text, supplementary, or diagnostic-only are active evidence; archived or superseded rows are excluded from current claims.
