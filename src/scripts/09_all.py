# %%
import pandas as pd
import torch
from sklearn.model_selection import train_test_split, StratifiedKFold

from src.utils.paths import DATA_DIR, RESULTS_DIR
from src.automl import Dataset, Baseline
from src.audits import endpoint_cold, endpoint_only

from itertools import combinations

# %%
pairs = pd.read_parquet(DATA_DIR / "metaesi" / "03_metaesi_pairs.parquet")
pooled = torch.load(DATA_DIR / "metaesi" / "03_mean_pooled_embeddings.pt", map_location="cpu", weights_only=True)

e3 = torch.stack([pooled[k] for k in pairs["e3"]])
sub = torch.stack([pooled[k] for k in pairs["sub"]])

X = torch.cat([e3, sub], dim=1).float()

df = pd.DataFrame(X, columns=[f"e3_emb_dim_{i}" for i in range(e3.shape[1])]+[f"sub_emb_dim_{i}" for i in range(sub.shape[1])])

df["e3"] = pairs["e3"].to_numpy()
df["sub"] = pairs["sub"].to_numpy()
df["target"] = pairs["label"].to_numpy()
# df["fold"] = pairs["fold"].to_numpy()
# new split
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
df["fold"] = 0
for fold, (_, test_idx) in enumerate(skf.split(df, df["target"])):
    df.iloc[test_idx, df.columns.get_loc("fold")] = fold

endpoint_labels = ["e3", "sub"]

# %%
train_valid_idx, test_idx = train_test_split(
    df.index,
    test_size=0.2,
    stratify=df["target"],
    random_state=42
)

_, valid_idx = train_test_split(
    train_valid_idx,
    test_size=0.125,
    stratify=df.loc[train_valid_idx, "target"],
    random_state=42
)

df["split"] = "train"
df.loc[valid_idx, "split"] = "valid"
df.loc[test_idx, "split"] = "test"

df.head()

# %%
# ds full4
ds_full4 = df.copy()

# build interaction features for ds_full4
interaction_features = {}

for a, b in combinations(endpoint_labels, 2):
    for i in range(1280):
        x = df[f"{a}_emb_dim_{i}"]
        y = df[f"{b}_emb_dim_{i}"]

        interaction_features[f"{a}_and_{b}_abs_diff_dim_{i}"] = abs(x - y)
        interaction_features[f"{a}_and_{b}_product_dim_{i}"] = x * y

ds_full4 = pd.concat([df, pd.DataFrame(interaction_features)], axis=1)

# ds concatenated
ds_concat = df

# ds endpoint ablation
results = endpoint_only(df, endpoints=endpoint_labels)

# ds endpoint only
ds_e3_only = results['e3']
ds_sub_only = results['sub']

# ds endpoint prior and prior loo
ds_prior = df
ds_prior_loo = df

# ds endpoint cold
ds_e3_cold = endpoint_cold(df, endpoint="e3")
ds_sub_cold = endpoint_cold(df, endpoint="sub")

# %%
# exps
experiments = {
    "full4": (ds_full4, endpoint_labels, "embedding", True),
    "concat": (ds_concat, endpoint_labels, "embedding", True),
    "e3_only": (ds_e3_only, None, "embedding", True),
    "sub_only": (ds_sub_only, None, "embedding", True),
    "prior": (ds_prior, endpoint_labels, "prior", True),
    "prior_loo": (ds_prior_loo, endpoint_labels, "prior_loo", True),
    "e3_cold": (ds_e3_cold, endpoint_labels, "embedding", False),
    "sub_cold": (ds_sub_cold, endpoint_labels, "embedding", False)
}

# %%
dataset_name = "metaesi"
data_dir = DATA_DIR / "09_all"
results_dir = RESULTS_DIR / "09_all"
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


