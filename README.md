# Stage-1 Baseline-Decomposition Release Package

This repository rebuilds the manuscript tables, figures, manifests, and validation reports from source-backed canonical audit tables. It does not retrain models or regenerate pLM embeddings by default.

[Article](https://doi.org/10.64898/2026.06.28.735130)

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

The default workflow writes final figures/tables under `article/figures` and `article/tables`. Set `RELEASE_ROOT=/path/to/output-root` to override this location. Optional experiment scripts under `experiments/` are archival source snapshots with original workspace paths; they are not the default portable rerun interface.

## Evidence Boundary

See `docs/CLAIMS_AND_NONCLAIMS.md`, `manifests/CLAIM_EVIDENCE_MATRIX.csv`, and `docs/REPRODUCIBILITY_REPORT.md` before reusing claims.

## License And Reuse

Code is released under the MIT License (`LICENSE`). Generated manuscript tables,
figure source data, figures, and audit text are intended for reuse with
attribution under CC BY 4.0 unless a file states otherwise. Third-party datasets,
pretrained model weights, original model repositories, and external benchmark
artifacts are not relicensed here; see `USAGE_AND_LICENSE.md` and
`docs/THIRD_PARTY_NOTICES.md`.

Public tables use `${WORKSPACE_ROOT}` aliases and manifest entries instead of
machine-local absolute paths. The `experiments/` directory contains provenance
snapshots, not a promise that every upstream artifact can be rerun from this
package alone.
