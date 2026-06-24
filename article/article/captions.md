# Fig.1
![Fig.1](./figures/main/fig1_full_frozen_baselines.png)

Figure 1. Full-input frozen pLM-derived benchmark references across three biological prediction case studies.

Generic tabular learners trained on frozen pLM-derived full-input features achieved strong task-specific reference performance for the MetaESI-derived E3–substrate evaluation, DeepGNHV human–virus protein-pair evaluation, and SAGEPhos kinase–substrate–site/window evaluation. Left, AUROC; right, AUPRC. Metric values are shown above bars. These values are presented as within-task benchmark references only and are not intended for direct comparison across case studies, which differ in prediction unit, class prevalence, representation, split definition, and downstream training procedure.

# Fig.2
![Fig.2](./figures/main/fig2_component_and_prior_controls.png)

Figure 2. Component-restricted and train-derived prior controls retain task-dependent predictive signal.

AUPRC is shown for frozen combined-input references, component-restricted inputs, and clean train-derived prior controls across the three case studies. Dashed horizontal lines indicate the positive prevalence in the evaluated test set. Left, MetaESI-derived row-level evaluation: E3-only and substrate-only frozen ESM2 controls are shown alongside a self-label-excluding endpoint-prior control. Middle, DeepGNHV diagnostics: human-only and virus-only ProtT5 controls are shown together with a clean endpoint-prior diagnostic evaluated on the original VF1 catalog. Right, SAGEPhos site/window task: site/window-only, kinase-only, substrate-only, local 11-mer window, and kinase/substrate/site-window prior controls are shown. Because feature sources and, for some supplementary diagnostics, evaluated row populations differ, the figure is intended for performance attribution within each task rather than direct estimation of numerical architecture contributions.

# Fig.3
![Fig.3](./figures/main/fig3_metaesi_gard_random_selector_control.png)

Figure 3. GARD-selected pooling does not outperform count-matched random token pooling in the evaluated frozen-token LightGBM pipeline.

Frozen ESM2 token representations were pooled over GARD-selected positions or over random positions matched for retained token count and sampled from both endpoints, the E3 endpoint, or the substrate endpoint. Error bars show the standard deviation reported in the source summary: five fold-level evaluations for GARD-selected pooling and 10 random seeds × five folds for each row-level random-control condition. The y-axes are truncated for visual resolution; conclusions are based on point estimates and source-summary variability, not visual bar height. Under the tested row-level evaluation, the observed point estimates did not show an advantage for GARD-selected pooling over count-matched random pooling. This comparison tests the information content of selected token identities within a fixed pooling and LightGBM readout, rather than the complete MetaESI architecture or interactions between GARD and downstream neural modules.

### Table 1. Key performance-attribution results across three pLM-based biological prediction case studies

| Case study | Evaluation setting | Frozen full-input reference<br>(AUROC / AUPRC) | Key restricted or prior control<br>(AUROC / AUPRC) | Selector or cold diagnostic<br>(AUROC / AUPRC) | Attribution-relevant observation |
|---|---|---:|---:|---:|---|
| MetaESI | Row-level split | 0.827 / 0.703 | Self-label-excluding endpoint prior: 0.846 / 0.676 | GARD-selected pooling: 0.819 / 0.683; random pooling: 0.820–0.823 / 0.682–0.684 | Train-derived endpoint-prior features and count-matched random token pooling supported performance numerically similar to the frozen-reference block under their respective evaluated settings. |
| DeepGNHV | Official VF1 split | 0.922 / 0.708 | Virus-only input: 0.701 / 0.213 | Cold-human: 0.830 / 0.401; cold-virus: 0.704 / 0.398; cold-both: 0.671 / 0.304 | The combined two-endpoint input was substantially stronger than either endpoint alone, while endpoint novelty reduced performance. |
| SAGEPhos | Provided test split | 0.896 / 0.893 | Site/window-only: 0.634 / 0.649; train-derived kinase/substrate/site-window prior: 0.704 / 0.700 | No source-backed cold diagnostic available | Local site/window information and train-derived site-inclusive prior features retained substantial predictive signal. |

**Caption.** Key performance-attribution results across three pLM-based biological prediction case studies. Metrics are reported as AUROC/AUPRC on the stated held-out evaluation rows and are intended for within-task interpretation only. MetaESI frozen full-input, endpoint-prior, and GARD/random analyses are separate evidence blocks with different feature constructions and downstream learners; they should not be interpreted as a single nested ablation chain. The DeepGNHV cold diagnostics use matched warm and endpoint-cold evaluation settings. SAGEPhos train-derived priors include exact site-window statistics. Complete source-backed metrics, additional control conditions, provenance metadata, and archived/superseded rows are provided in Supplementary Data 1.
