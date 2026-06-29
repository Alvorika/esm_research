# Final Audit Report

## 1. Executive Status

Status: **ready for manuscript finalization with explicit caveats**.

All durable outputs for this pass are under `/repo/article`. The package rebuilds tables and figures from canonical source-backed CSV files and does not rerun expensive training or embedding generation.

## 2. Repository Topology

See `repo/docs/REPOSITORY_TOPOLOGY.md` and `repo/manifests/source_repositories.csv`. The release package was assembled as a standalone tree inside the parent `${WORKSPACE_ROOT}` repository; no nested `.git` directory was initialized.

## 3. Manuscript Version Audited

Selected manuscript: `/repo/article/final_manuscript_v0.md`. Snapshot: `repo/docs/manuscript_source_snapshot.md`. Source metadata: `repo/docs/MANUSCRIPT_SOURCE.md`.

## 4. Main Claims Verified

- MetaESI current full4 row ESM2 AutoGluon rerun: AUROC 0.826601 / AUPRC 0.703110. The older five-fold feature-ablation full4 row is retained only as archived/provenance context.
- MetaESI clean degree-only block: primary inner-OOF LogisticRegression AUROC 0.845518 / AUPRC 0.676335; training-row degree features exclude self-label information.
- MetaESI selector-control block: GARD-selected pooling AUROC 0.8189 / AUPRC 0.682541 and count-matched random controls with similar observed row-split performance under fixed LightGBM.
- DeepGNHV block: Figure 1 includes both ProtT5 full4 AUROC 0.913053 / AUPRC 0.689641 and concat_hv AUROC 0.921569 / AUPRC 0.708283 as full-input frozen references.
- SAGEPhos block: B6 combined/site-conditioned baseline AUROC 0.896406 / AUPRC 0.892856; prediction unit is kinase-substrate-site/window.

## 5. Figures And Tables Generated

- Figures: `18` files listed in `figures/FIGURE_MANIFEST.csv`.
- Tables: `0` files listed in `tables/TABLE_MANIFEST.csv`.
- Figure source data: `figures/source_data/*.csv`.

## 6. Reproduction Status

Validation status: `pass`. Details: `repo/docs/VALIDATION_SUMMARY.md`, `repo/docs/SMOKE_TEST_SUMMARY.md`, and `repo/docs/REPRODUCIBILITY_REPORT.md`.

## 7. Extended Experiments Found

- MetaESI GARD/random sampling, metrics, configs, residue counts, and compact outputs are preserved under `repo/experiments/extended/metaesi_gard_random/`.
- E3-substrate to generic PPI transfer diagnostics are preserved under `repo/experiments/extended/transfer/e3_to_ppi/` and `repo/results/extended/transfer/`.

## 8. Superseded/Archive Material

Old or protocol-mismatched MetaESI degree-only results around AUPRC 0.47/0.59 are not selected for final figures. The clean self-label-excluding degree rerun supersedes them for the manuscript degree-control claim. Archive details are in `tables/audit/archived_superseded_results.csv` and `repo/docs/CONFLICT_LOG.md`.

## 9. Missing Evidence

Current repository artifacts do not establish hard/matched-negative robustness, family/homology-aware splits, or SAGEPhos kinase-/substrate-/site-cold evaluation. These are listed as missing/not established, not as failed results.

## 10. Conflicts Or Discrepancies

No source-backed numeric contradiction was found against the final canonical audit tables. Main interpretation caveats remain: do not treat controls as additive, do not label SAGEPhos as pure pair prediction, and do not interpret GARD/random similarity as a formal equivalence result.

## 11. Decisions Required

See `DECISIONS_REQUIRED.md`.

## 12. Exact Next Command

```bash
cd /repo
make all
```

The Makefile defaults to `uv run python`. If dependencies are already installed elsewhere, override with `PYTHON=/path/to/python make all`.
