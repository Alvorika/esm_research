# Experiment Snapshots

Files under `experiments/` are provenance-preserving snapshots of local audit/reproduction scripts. Many retain literal `${WORKSPACE_ROOT}` defaults from the source environment. They are included to make the evidence trail inspectable, not as the default portable rerun interface.

Use `repo/scripts/rebuild_release_materials.py` and the Makefile for the portable table/figure/audit rebuild. Full experiment reruns require the external datasets, embeddings, model caches, and path overrides listed in `data/manifests/LARGE_ARTIFACTS.csv` and `configs/paths.example.yaml`.
