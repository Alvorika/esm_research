# Claims And Non-Claims

## Supported Framing

- Strong benchmark performance can coexist with substantial representation-, endpoint/site-, degree/database-prior-, and selector/restriction-control signal.
- Benchmark utility and attribution are distinct questions.
- Controls are overlapping diagnostics and should not be summed or subtracted as purified architecture contribution.
- SAGEPhos is kinase-substrate-site/window prediction.
- MetaESI current full-input AutoGluon, manual endpoint-ablation ensemble, clean endpoint-prior, and GARD/random LightGBM blocks are separate evidence blocks.
- DeepGNHV clean endpoint priors use original VF1 catalog rows and are a full-catalog diagnostic, not a strict cache-filtered pLM ablation.
- SAGEPhos clean priors include kinase, substrate, and exact 11-mer/site-window statistics and should be labeled as site-window-inclusive priors.
- The eight DeepGNHV/SAGEPhos clean prior runs passed self-label-exclusion checks and used no exact pair identity/frequency or sequence embeddings.

## Statements To Avoid

- Do not claim leakage.
- Do not state that the models merely memorize.
- Do not claim absence of biological learning.
- Do not state that the architectures have no possible value.
- Do not claim MetaESI or GARD is invalid.
- Do not claim hard/matched-negative robustness; current artifacts do not establish it.
- Do not interpret raw control AUPRC divided by full AUPRC as a recovered biological-signal fraction.
