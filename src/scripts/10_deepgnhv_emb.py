import pandas as pd
import torch
import numpy as np

from sklearn.model_selection import StratifiedKFold

from src.utils.paths import DATA_DIR, RESULTS_DIR
from src.utils.esm_utils import load_esm, esm_batch

from pathlib import Path


# pairs
root = DATA_DIR / "deepgnhv/VF1"
split_mapping = {
    "Train": "train",
    "Test": "valid",
    "C1Virus": "test",
    "C2Virus": "cold_test",
}

df = pd.concat(
    [
        pd.read_csv(
            root / f"VirusAppear_VF1_{source}_{kind}_list.txt",
            sep="\t",
            header=None,
            names=["human", "virus", "label"],
        ).assign(split=split)
        for source, split in split_mapping.items()
        for kind in ("positive", "negative")
    ],
    ignore_index=True,
)
df.head()
skf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

df["fold"] = -1
train = df[df["split"] == "train"]

for fold, (_, val_idx) in enumerate(skf.split(train, train["label"])):
    df.loc[train.index[val_idx], "fold"] = fold

df.to_parquet(DATA_DIR / "deepgnhv/10_deepgnhv_pairs.parquet", index=False)
df
# extract sequences from the original PDBs
from Bio.Data.PDBData import protein_letters_3to1
from Bio.PDB import PDBParser
from Bio.PDB.PDBExceptions import PDBConstructionException

from tqdm.auto import tqdm

parser = PDBParser(QUIET=True)

def pdb_to_seq(pdb_path):
    model = parser.get_structure(pdb_path.stem, pdb_path)[0]
    chains = list(model.get_chains())
    if len(chains) != 1:
        raise ValueError("expected one chain")

    residues = []
    for residue in chains[0]:
        if not all(atom in residue for atom in ("N", "CA", "C")):
            break
        residues.append(protein_letters_3to1.get(residue.get_resname(), "X"))
    return "".join(residues)
proteins = []
missing = []

for endpoint in ("human", "virus"):
    pdb_dir = DATA_DIR / f"deepgnhv/{endpoint}_pdb"
    for protein_id in tqdm(df[endpoint].unique()):
        pdb_path = pdb_dir / f"{protein_id}.pdb"
        try:
            seq = pdb_to_seq(pdb_path)
        except (
            FileNotFoundError,
            PDBConstructionException,
            IndexError,
            ValueError,
            KeyError,
        ) as exc:
            missing.append((endpoint, protein_id, type(exc).__name__))
            print(f"Failed: {protein_id}: {exc!r}")
            continue
        if seq:
            proteins.append((protein_id, seq))
        else:
            missing.append((endpoint, protein_id, "empty sequence"))

protein_df = pd.DataFrame(proteins, columns=["id", "seq"]).drop_duplicates("id")
protein_df["length"] = protein_df["seq"].str.len()
print(f"{len(protein_df)} sequences, {len(missing)} missing")
print(protein_df.head())

protein_df.to_parquet(DATA_DIR / "deepgnhv/10_deepgnhv_proteins.parquet", index=False)
# load the local ProtT5 checkpoint
from transformers import T5EncoderModel, T5Tokenizer

model_path = DATA_DIR / "deepgnhv/prot_t5_xl_uniref50"
device = "cuda:0" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device.startswith("cuda") else torch.float32
print(f"Using device: {device}")
tokenizer = T5Tokenizer.from_pretrained(model_path, do_lower_case=False, local_files_only=True)
model = T5EncoderModel.from_pretrained(model_path, dtype=dtype, local_files_only=True).to(device).eval()
# embed one full sequence at a time, excluding EOS from the mean
import re

pooled = {}
with torch.inference_mode():
    for protein_id, seq in tqdm(protein_df[["id", "seq"]].itertuples(index=False, name=None), total=len(protein_df)):
        seq = " ".join(re.sub(r"[UZOB]", "X", seq))
        tokens = tokenizer(seq, add_special_tokens=True, return_tensors="pt").to(device)
        hidden = model(**tokens).last_hidden_state[0, :-1]
        pooled[protein_id] = hidden.float().mean(dim=0).cpu()
# save separately from the historical ProtT5 cache
save_dir = DATA_DIR / "deepgnhv"
save_dir.mkdir(parents=True, exist_ok=True)

torch.save(pooled, save_dir / "10_deepgnhv_prott5_pdb_mean_pooled_embeddings.pt")