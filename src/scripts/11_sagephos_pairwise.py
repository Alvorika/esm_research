import pandas as pd
import torch

from src.utils.paths import DATA_DIR, RESULTS_DIR
from src.automl import Dataset, Baseline
from src.audits import endpoint_cold, endpoint_only

from itertools import combinations
### SAGEPhos
pairs = pd.read_parquet(DATA_DIR / "sagephos/10_sagephos_pairs.parquet")
pooled = torch.load(DATA_DIR / "sagephos/10_sagephos_mean_pooled_embeddings.pt", map_location="cpu", weights_only=True)

# map emb to build df
kin = torch.stack([pooled[k] for k in pairs["kin_id"]])
sub = torch.stack([pooled[k] for k in pairs["sub_id"]])
site = torch.stack([pooled[k] for k in pairs["11_mer"]])
pairs
X = torch.cat([kin, sub, site], dim=1).float()
X.shape
df = pd.DataFrame(X, columns=[f"kin_emb_dim_{i}" for i in range(kin.shape[1])]+[f"sub_emb_dim_{i}" for i in range(sub.shape[1])]+[f"site_emb_dim_{i}" for i in range(site.shape[1])])

df["kin"] = pairs["kin_id"].to_numpy()
df["sub"] = pairs["sub_id"].to_numpy()
df["site"] = pairs["11_mer"].to_numpy()
df["target"] = pairs["label"].to_numpy()
df["fold"] = pairs["fold"].to_numpy()
df["split"] = pairs["split"].to_numpy()

df.head()
endpoint_labels = ["kin", "sub", "site"]


kin_sub = df.drop(columns=[f"site_emb_dim_{i}" for i in range(1280)])
kin_site = df.drop(columns=[f"sub_emb_dim_{i}" for i in range(1280)])
sub_site = df.drop(columns=[f"kin_emb_dim_{i}" for i in range(1280)])
# exps
experiments = {
    # "full": (ds_full, endpoint_labels, "embedding", True),
    # "concat": (ds_concat, endpoint_labels, "embedding", True),
    # "kin_only": (ds_kin_only, None, "embedding", True),
    # "sub_only": (ds_sub_only, None, "embedding", True),
    # "site_only": (ds_site_only, None, "embedding", True),
    # "prior": (ds_prior, endpoint_labels, "prior", True),
    # "prior_loo": (ds_prior_loo, endpoint_labels, "prior_loo", True),
    # "kin_cold": (ds_kin_cold, endpoint_labels, "embedding", False),
    # "sub_cold": (ds_sub_cold, endpoint_labels, "embedding", False),
    # "site_cold": (ds_site_cold, endpoint_labels, "embedding", False)
    "kin_sub": (kin_sub, endpoint_labels, "embedding", True),
    "kin_site": (kin_site, endpoint_labels, "embedding", True),
    "sub_site": (sub_site, endpoint_labels, "embedding", True),
}
dataset_name = "sagephos"
data_dir = DATA_DIR / "11_sagephos_benchmarks"
results_dir = RESULTS_DIR / "11_sagephos_benchmarks"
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
for name, (ds, endpoints, feature_mode, holdout) in experiments.items():
    run_experiment(ds, name, endpoints=endpoints, feature_mode=feature_mode, holdout=holdout)