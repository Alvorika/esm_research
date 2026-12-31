# pLM research

## Overview
This repository contains the code and experimental results for the preprint ["Performance Attribution in pLM-Based Biological Relation Prediction"](https://doi.org/10.64898/2026.06.28.735130).

The main goal of this work is to investigate the sources of predictive performance in protein language model-based methods for biological relation prediction. The project is currently in Stage 1, which aims to raise questions and awareness about rigorous evaluation of pLM-based methods.

## Environment
All experiments were conducted inside a Docker container with GPU access provided by the NVIDIA Container Toolkit on the host system.

| Component | Version |
|-----------|---------|
| Python | 3.12.13 |
| PyTorch | 2.10.0+cu128 |
| CUDA (PyTorch build) | 12.8 |
| NVIDIA Container Toolkit (host) | 1.17.5 |


The Python environment can be reproduced using:
```bash
uv sync --locked
```
Alternatively, dependencies can be installed using pip:
```bash
pip install -r requirements.txt
```

## Data Preparation

### UniProt

Protein sequences were obtained from [UniProtKB/Swiss-Prot release 2026_02](https://ftp.uniprot.org/pub/databases/uniprot/previous_releases/release-2026_02/knowledgebase/) (June 10, 2026).

- Local path: `data/uniprot/uniprot_sprot.xml.gz`
- SHA-256 of the original local file: `832ea5f84ef8860e56892c7fcbf022cd932abd48f859a7de0e7ec3ca36099cf4`

### MetaESI

Download `data/human/dataset/dataset.csv` from the [original dataset](https://zenodo.org/records/16730897) and place it at `data/metaesi/dataset.csv`.

Data preparation and embedding generation are documented in `notebook/`.

To run `notebook/09_all.ipynb` or `src/scripts/09_all.py`, place the prepared files `03_metaesi_pairs.parquet` and `03_mean_pooled_embeddings.pt` under `data/metaesi/`.

### DeepGNHV

- **Interaction pairs:** [DeepGNHV VF1](https://github.com/bioboy0415/DeepGNHV/tree/33394da4230bf4b22e6f0c59f50f1baf69109632/data/pair_data/VF1).
- **Human structures:** [AlphaFold DB v6](https://ftp.ebi.ac.uk/pub/databases/alphafold/v6/), `UP000005640_9606_HUMAN_v6.tar`.
- **Viral structures:** [Zenodo 15180938 (v1)](https://doi.org/10.5281/zenodo.15180938), `alphafold2_virus_pdb.zip`.
- **Protein language model:** [ProtT5-XL-UniRef50](https://huggingface.co/Rostlab/prot_t5_xl_uniref50/tree/973be27c52ee6474de9c945952a8008aeb2a1a73).

For DeepGNHV data preparation, place the eight VF1 `.txt` files directly under `data/deepgnhv/VF1/`, the human and viral `<protein_id>.pdb` files under `data/deepgnhv/human_pdb/` and `data/deepgnhv/virus_pdb/`, respectively, and the local ProtT5 model files under `data/deepgnhv/prot_t5_xl_uniref50/`.

Note that we used AlphaFold DB v6 instead of v4 as specified in the original DeepGNHV repository.

The original Train, Test, C1Virus and C2Virus splits were used for training, validation, holdout testing and cold-start testing, respectively.

See `notebook/10_3_datasets.ipynb` and `src/scripts/10_deepgnhv_emb.py` for data preparation and embedding generation.


### SAGEPhos

Download [SAGEPhos_dataset.zip (v1.0.0)](https://github.com/ZhangJJ26/SAGEPhos/releases/download/v1.0.0/SAGEPhos_dataset.zip) and place `train.csv`, `valid.csv`, and `test.csv` under `data/sagephos/sagephos_release/`.

The original dataset splits were retained. Six records involving Q8WZ42 (titin) were excluded.

See `notebook/10_3_datasets.ipynb` for data preparation and embedding generation.

## Experiments

### Data preprocessing

Notebooks 01-03 are used for preprocessing MetaESI dataset, notebook 10 is used for preprocessing DeepGNHV and SAGEPhos datasets. 

**NOTE**: In 09_all.ipynb, MetaESI fold assignments are generated on the entire dataset before filtering to the training partition, whereas the Methods section describes fold generation on the training split. Will align this in the next revision.

Before running the preprocessing notebooks, create the directories data/esm_embeddings/ and data/sagephos/emb/ for storing the generated embeddings.

For DeepGNHV, rename the extracted AlphaFold DB files from `AF-<protein_id>-model_v6.pdb` to `<protein_id>.pdb` before running data preparation.

### pLMs

Both MetaESI and SAGEPhos use the pretrained ESM-2 model `esm2_t33_650M_UR50D`. Before running embedding generation, download `esm2_t33_650M_UR50D.pt` and `esm2_t33_650M_UR50D-contact-regression.pt` to `data/models/esm2/`.

ProtT5-XL-UniRef50 is used for DeepGNHV. Before running embedding generation, download the model to `data/deepgnhv/prot_t5_xl_uniref50/`.

### Main experiments
The main experiments are conducted in notebook 09 and the two notebooks numbered 11. Notebook 12 is used for analyzing endpoint-level statistics for all 3 datasets. Notebook 13 checks whether `pdb_to_seq()` prematurely terminates sequence extraction from PDB files.

`src/audits.py`: Protocol code for `endpoint_only`, `endpoint_prior`, `endpoint_prior_loo` and `endpoint_cold` experiments. 

`src/automl.py`: Dataset standardization and experiment pipeline construction.

`src/scripts/`: Scripts for running the experiments 09 and 11, and 10 embedding for DeepGNHV.

Other files in `src/utils`:
|File|Description|
|----|-----------|
|`esm_utils.py`|Extracting embeddings from ESM models|
|`ml_utils.py`|ROC, PRC, and other metrics for binary classification|
|`paths.py`|Get current paths of the project|
|`uniprot_parser.py`|Parse UniProt XML files|

## Results
Experimental results are stored in results/.

Log files for all experiments are stored in logs/.

The manuscript and supplementary materials are stored in preprint_v0/.

## Contact

If you have any questions or encounter any issues, feel free to open an issue or contact me via email on my GitHub profile.

## License

The source code is released under the MIT License. Third-party materials remain subject to their respective licenses.