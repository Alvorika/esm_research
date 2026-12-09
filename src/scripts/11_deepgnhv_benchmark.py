# %%
import pandas as pd
import torch
from pathlib import Path

from sklearn.model_selection import StratifiedKFold

from src.utils.paths import DATA_DIR, RESULTS_DIR
from src.automl import Dataset, Baseline
from src.audits import endpoint_cold, endpoint_only

from itertools import combinations

# %% [markdown]
# ### DeepGNHV

# %%
pairs = pd.read_parquet(DATA_DIR / "deepgnhv/10_deepgnhv_pairs.parquet")
pooled = torch.load(DATA_DIR / "deepgnhv/10_deepgnhv_prott5_pdb_mean_pooled_embeddings.pt", map_location="cpu", weights_only=True)

mask = (pairs["human"].isin(pooled.keys()) & pairs["virus"].isin(pooled.keys()))

missing_pairs = pairs[~mask].copy()
pairs = pairs[mask].reset_index(drop=True)

cold_pairs = pairs[pairs["split"] == "cold_test"].reset_index(drop=True)
pairs = pairs[pairs["split"] != "cold_test"].reset_index(drop=True)

# map emb to build df
human = torch.stack([pooled[k] for k in pairs["human"]])
virus = torch.stack([pooled[k] for k in pairs["virus"]])

human_cold = torch.stack([pooled[k] for k in cold_pairs["human"]])
virus_cold = torch.stack([pooled[k] for k in cold_pairs["virus"]])

print(pairs, cold_pairs)

# %%
# drop 6130 missing pairs and add fold splits
skf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

pairs["fold"] = -1
train = pairs[pairs["split"] == "train"]

for fold, (_, val_idx) in enumerate(skf.split(train, train["label"])):
    pairs.loc[train.index[val_idx], "fold"] = fold

print(missing_pairs.groupby(["split", "label"]).size())
pairs.to_parquet(DATA_DIR / "deepgnhv/11_deepgnhv_pairs_filtered.parquet")
cold_pairs.to_parquet(DATA_DIR / "deepgnhv/11_deepgnhv_cold_pairs_filtered.parquet")

print(pairs, cold_pairs)

# %%
X = torch.cat([human, virus], dim=1).float()
X.shape

# %%
df = pd.DataFrame(X, columns=[f"human_emb_dim_{i}" for i in range(human.shape[1])]+[f"virus_emb_dim_{i}" for i in range(virus.shape[1])])

df["human"] = pairs["human"].to_numpy()
df["virus"] = pairs["virus"].to_numpy()
df["target"] = pairs["label"].to_numpy()
df["fold"] = pairs["fold"].to_numpy()
df["split"] = pairs["split"].to_numpy()

df.head()

# %%
cold_df = pd.DataFrame(torch.cat([human_cold, virus_cold], dim=1).float(), columns=[f"human_emb_dim_{i}" for i in range(human.shape[1])]+[f"virus_emb_dim_{i}" for i in range(virus.shape[1])])

cold_df["human"] = cold_pairs["human"].to_numpy()
cold_df["virus"] = cold_pairs["virus"].to_numpy()
cold_df["target"] = cold_pairs["label"].to_numpy()
cold_df["fold"] = -1
cold_df["split"] = "test"
cold_df.head()

# %%
endpoint_labels = ["human", "virus"]

# %%
# ds full
# ds_full = df.copy()

# build interaction features for ds_full
# interaction_features = {}

# for a, b in combinations(endpoint_labels, 2):
#     for i in range(1280):
#         x = df[f"{a}_emb_dim_{i}"]
#         y = df[f"{b}_emb_dim_{i}"]

#         interaction_features[f"{a}_and_{b}_abs_diff_dim_{i}"] = abs(x - y)
#         interaction_features[f"{a}_and_{b}_product_dim_{i}"] = x * y

# ds_full = pd.concat([df, pd.DataFrame(interaction_features)], axis=1)

# ds concatenated
ds_concat = df

# ds endpoint ablation
results = endpoint_only(df, endpoints=endpoint_labels)

# ds endpoint only
ds_human_only = results['human']
ds_virus_only = results['virus']

# ds endpoint prior and prior loo
ds_prior = df
ds_prior_loo = df

# ds endpoint cold
# ds_kin_cold = endpoint_cold(df, endpoint="kin")
# ds_sub_cold = endpoint_cold(df, endpoint="sub")
# ds_site_cold = endpoint_cold(df, endpoint="site")

# %%
# exps
experiments = {
    # "full": (ds_full, endpoint_labels, "embedding", True),
    "concat": (ds_concat, endpoint_labels, "embedding", True),
    "human_only": (ds_human_only, None, "embedding", True),
    "virus_only": (ds_virus_only, None, "embedding", True),
    "prior": (ds_prior, endpoint_labels, "prior", True),
    "prior_loo": (ds_prior_loo, endpoint_labels, "prior_loo", True),
}

del human, virus, human_cold, virus_cold, X, pooled

# %%
dataset_name = "deepgnhv"
data_dir = DATA_DIR / "11_deepgnhv_benchmarks"
results_dir = RESULTS_DIR / "11_deepgnhv_benchmarks"
backends = ["autogluon", "sklearn"]



def baseline_pipeline(bl, holdout=True):
    bl.run_cv(plotting=True)
    if holdout:
        bl.fit_final()
        bl.evaluate_test(plotting=True)

def run_experiment(ds, name, endpoints=None, feature_mode=None, holdout=True):

    run_ds = Dataset(
        df=ds,
        label="target",
        endpoints=endpoints,
        split_col="split",
        feature_mode=feature_mode,
    )

    for backend in backends:
        print(f"Running {dataset_name} | {name} | {backend}", flush=True)
        bl = Baseline(
            dataset=run_ds,
            data_dir=data_dir,
            results_dir=results_dir,
            backend=backend,
            folder_name=f"{dataset_name}_{name}_{backend}",
            note=f"{dataset_name} | {name} | {backend}"
        )

        baseline_pipeline(bl, holdout=holdout)

# %%
for name, (ds, endpoints, feature_mode, holdout) in experiments.items():
    run_experiment(ds, name, endpoints=endpoints, feature_mode=feature_mode, holdout=holdout)

# %%
# cold_test, run separately after all other experiments

ds_cold = Dataset(
    df=pd.concat([df[df["split"] != "test"], cold_df], ignore_index=True),
    label="target",
    endpoints=endpoint_labels,
    split_col="split",
    feature_mode="embedding"
)

bl_cold = Baseline(
    dataset=ds_cold,
    data_dir=data_dir,
    results_dir=results_dir,
    backend="autogluon",
    folder_name=f"{dataset_name}_cold_test_autogluon",
    note=f"{dataset_name} | cold_test | autogluon"
)

model_dir = data_dir / "autogluon_models"

model_paths = sorted([
    path / "final"
    for path in model_dir.iterdir()
    if path.name.startswith("deepgnhv_concat_autogluon_")
    and (path / "final/predictor.pkl").is_file()
])
assert model_paths, "No saved concat model found."
print(f"Loading model: {model_paths[-1]}")

bl_cold.evaluate_test(plotting=True, load_autogluon=model_paths[-1])


