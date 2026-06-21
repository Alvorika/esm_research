# Conflict Log

- No filename collision was allowed to overwrite source snapshots silently; copied files are namespaced by task/experiment.
- The older MetaESI degree-only/result-planning artifacts are classified as archive/superseded or protocol-mismatched, not selected for final figures.
- DeepGNHV Figure 1 uses `concat_hv` by explicit selection rule; ProtT5 full4 remains in complete tables.
- DeepGNHV cold diagnostics are labeled concat_hv endpoint-cold diagnostics, not full4 and not hard-negative results.
- DeepGNHV clean prior diagnostics use original VF1 catalog rows and should not be directly subtracted from cache-filtered pLM rows as an architecture contribution.
- SAGEPhos clean prior diagnostics include exact 11-mer/site-window statistics and are labeled as kinase/substrate/site-window priors.
