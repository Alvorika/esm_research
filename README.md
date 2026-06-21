# Stage-1 Baseline-Decomposition Release Package

This repository rebuilds the manuscript tables, figures, manifests, and validation reports from source-backed canonical audit tables. It does not retrain models or regenerate pLM embeddings by default.

## Quick Start

```bash
make all
```

The Makefile defaults to `uv run python`, using this repository's `pyproject.toml`. If you already have `numpy`, `pandas`, and `matplotlib` installed, you can override it:

```bash
PYTHON=python3 make all
```

Useful individual targets:

```bash
make audit
make validate-results
make tables
make figures
make smoke-test
```

The default workflow writes final figures/tables one directory above `repo/`, under `../figures`, `../tables`, and root audit reports. Optional experiment scripts under `experiments/` are archival source snapshots with original workspace paths; they are not the default portable rerun interface.

## Evidence Boundary

See `docs/CLAIMS_AND_NONCLAIMS.md`, `manifests/CLAIM_EVIDENCE_MATRIX.csv`, and `docs/REPRODUCIBILITY_REPORT.md` before reusing claims.
