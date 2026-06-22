# Usage And License Notes

This release package is intended to make the manuscript tables, figures, audit
manifests, and compact provenance snapshots inspectable and rebuildable. The
default commands rebuild release materials from packaged canonical CSV files;
they do not retrain original models, regenerate pLM embeddings, or download
third-party datasets.

## License Scope

- Code in this repository is released under the MIT License in `LICENSE`.
- Manuscript-derived tables, figure source data, generated figures, and audit
  text produced by this repository are intended for reuse with attribution under
  CC BY 4.0, unless a specific file states otherwise.
- Third-party datasets, pretrained model weights, original model repositories,
  database exports, and external benchmark artifacts are not relicensed here.
  Their use remains governed by their original licenses, terms, and citation
  requirements.

## Provenance Paths

Public tables use `${WORKSPACE_ROOT}` aliases or release-relative manifest
entries instead of machine-local absolute paths. Internal source paths are
provided only as provenance pointers into the audit workspace or copied release
snapshots. They are not a portable default rerun interface.

## Data Availability Boundary

This package contains compact source-backed summaries and selected scripts or
manifests needed to verify the reported v0 evidence. Large raw datasets, pLM
embedding matrices, pretrained model weights, and original third-party inputs
must be obtained from their upstream sources where permitted. See
`docs/THIRD_PARTY_NOTICES.md`, `docs/REPRODUCTION_COMMANDS.md`, and
`manifests/SOURCE_MAP_PUBLIC.csv`.
