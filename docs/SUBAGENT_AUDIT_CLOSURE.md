# Subagent Audit Closure

Six parallel subagents audited the final package:

| Area | Report | Initial verdict | Closure status |
|---|---|---|---|
| Workspace/Git conflicts | `repo/audit_subagents${WORKSPACE_ROOT}_git_conflict_audit.md` | FAIL | Addressed for package-level release materials: integrity manifests now pass; canonical input/source provenance map added; stale idea path corrected; dirty parent workspace remains documented rather than modified. |
| Experiment/provenance full scan | `repo/audit_subagents/experiment_provenance_full_scan.md` | FAIL | Addressed by adding `SOURCE_PROVENANCE_MAP.csv`, 8 MetaESI cold catalog rows, SAGEPhos omitted-row ledger, DeepGNHV/MetaESI archive rows, and expanded `LARGE_ARTIFACTS.csv`. |
| Claim-to-evidence | `repo/audit_subagents/claim_to_evidence_audit.md` | PASS with one table FAIL | Addressed: SAGEPhos Table 1 count changed from `29375 / NA / 3672` to `29375 / 3672 / 3672`. |
| Reproducible repo | `repo/audit_subagents/reproducible_repo_audit.md` | FAIL | Addressed for default rebuild: Makefile defaults to `uv run python`; README includes install/override guidance; `experiments/README.md` labels copied experiment files as archival snapshots; integrity manifests pass. Full experiment reruns remain workspace/data dependent by design. |
| Figures/tables | `repo/audit_subagents/figures_tables_audit.md` | PASS | No required fixes. |
| Independent final review | `repo/audit_subagents/independent_final_review.md` | FAIL | Addressed for manifest integrity and redistribution wording. Public license choice remains an author-side deposition decision, not an evidence-traceability blocker. |

Final package checks after closure:

- `make all` completed with exit code 0 using the package Makefile default.
- `repo/docs/validation_summary.json`: pass.
- `repo/docs/SMOKE_TEST_SUMMARY.md`: pass.
- `repo/docs/INTEGRITY_VALIDATION.md`: pass.
- `MATERIALS_MANIFEST.csv` uses a documented self-reference exception for its own row.
- `repo/manifests/SHA256SUMS` omits its own self-hash by design.

Remaining author decisions are listed in `DECISIONS_REQUIRED.md`.
