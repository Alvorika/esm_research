# Experiment Implementation Map

The publication scripts in this directory rebuild tables, figures, manifests,
and validation reports. The model-training implementations used for the main
Figure 1 results are preserved under `../experiments/main/`.

These files are source snapshots from the audit workspace. They document the
actual feature construction, learner configuration, prediction, and metric
logic, but are not packaged as a turnkey training suite. Original datasets,
precomputed pLM embeddings, AutoGluon model dependencies, and path overrides
must be supplied separately.

## Figure 1 implementations

### MetaESI full input

- Entry point: `experiments/main/metaesi_full4_latest/main.py`
- Expands each MetaESI source row into one positive and two supplied negative
  pairs.
- Mean-pools frozen ESM2 layer-33 residue embeddings.
- Constructs `[E3, substrate, abs(E3-substrate), E3*substrate]`.
- Trains LogisticRegression and AutoGluon and writes split predictions and
  classification metrics.

The saved result shown in Figure 1 is colocated with this script under
`experiments/main/metaesi_full4_latest/`.

### DeepGNHV full-input and two-endpoint references

- Pair catalog and full pair-feature implementation:
  `experiments/main/deepgnhv/run_full4_lightgbm.py`
- Full-input AutoGluon entry point:
  `experiments/main/deepgnhv/run_full4_autogluon.py`
- Two-endpoint concatenation entry point:
  `experiments/main/deepgnhv/run_endpoint_ablation_autogluon.py`

The helper script loads the official VF1 pair catalogs, indexes endpoint
embeddings, and constructs pair features. The AutoGluon scripts implement the
full pair-feature and concatenated human/virus endpoint experiments shown in
Figure 1.

### SAGEPhos combined input

- Training entry point: `experiments/main/sagephos/run_baselines.py`
- Feature construction and learners:
  `experiments/main/sagephos/sagephos_baseline/modeling.py`
- Dataset processing:
  `experiments/main/sagephos/prepare_dataset.py` and
  `experiments/main/sagephos/sagephos_baseline/data.py`
- Frozen embedding preparation:
  `experiments/main/sagephos/embed_sequences.py` and
  `experiments/main/sagephos/sagephos_baseline/embeddings.py`

The Figure 1 combined-input result uses the kinase, substrate, and
site/window embedding blocks defined as `B6_combined` in the source snapshot.

## Boundaries

- Model weights and large embedding arrays are intentionally not copied.
- Literal workspace paths are retained to preserve provenance.
- See `data/manifests/LARGE_ARTIFACTS.csv` for excluded large dependencies.
- See `manifests/SOURCE_MAP_PUBLIC.csv` for the source-to-release mapping and
  checksums.
