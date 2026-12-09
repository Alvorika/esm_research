import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import StratifiedGroupKFold

from itertools import combinations


def endpoint_only(df, endpoints, label="target"):
    results = {}

    metadata = [label, "fold", "split"]

    for endpoint in endpoints:
        cols = df.columns[df.columns.str.startswith(f"{endpoint}_emb_dim_")].tolist()

        if not cols:
            raise ValueError(f"No embedding columns found: {endpoint}")

        results[endpoint] = df.loc[:, cols + metadata].copy()

    return results
        

def add_pairwise_interactions(df, endpoints):
    features = {}

    for a, b in combinations(endpoints, 2):
        features[f"{a}_{b}_rate_product"] = (
            df[f"{a}_rate"] * df[f"{b}_rate"]
        )

        features[f"{a}_{b}_rate_abs_diff"] = (
            abs(df[f"{a}_rate"] - df[f"{b}_rate"])
        )

        features[f"{a}_{b}_count_log_product"] = (
            np.log1p(df[f"{a}_n"]) * np.log1p(df[f"{b}_n"])
        )

    return pd.DataFrame(features, index=df.index)


def get_prior(reference_df, query_df, endpoints, label="target"):
    features = {}

    for endpoint in endpoints:
        stats = reference_df.groupby(endpoint)[label].agg(n="count", positive="sum")

        n = query_df[endpoint].map(stats["n"]).fillna(0)
        pos = query_df[endpoint].map(stats["positive"]).fillna(0)

        features.update({
            f"{endpoint}_n": n,
            f"{endpoint}_positive": pos,
            f"{endpoint}_rate": (pos + 1) / (n + 2),
            f"{endpoint}_unseen": (n == 0).astype(int),
        })

    # interactions between endpoints
    interaction_features = add_pairwise_interactions(
        pd.DataFrame(features, index=query_df.index),
        endpoints
    )
    features.update(interaction_features.to_dict('series'))

    return pd.DataFrame(features, index=query_df.index)


def endpoint_prior(df, endpoints, label="target"):

    skf = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    features = None

    for train_idx, val_idx in skf.split(df, df[label]):
        reference_df = df.iloc[train_idx]
        query_df = df.iloc[val_idx]

        fold_features = get_prior(reference_df, query_df, endpoints, label)

        if features is None:
            features = pd.DataFrame(
                index=df.index,
                columns=fold_features.columns,
                dtype=float
            )

        features.iloc[val_idx] = fold_features.to_numpy()

    return features


def endpoint_prior_loo(df, endpoints, label="target"):
    features = {}

    for endpoint in endpoints:
        n = df.groupby(endpoint)[label].transform("count") - 1
        pos = df.groupby(endpoint)[label].transform("sum") - df[label]

        features.update({
            f"{endpoint}_n": n,
            f"{endpoint}_positive": pos,
            f"{endpoint}_rate": (pos + 1) / (n + 2),
            f"{endpoint}_unseen": (n == 0).astype(int),
        })

    features = pd.DataFrame(features, index=df.index)

    return pd.concat([features, add_pairwise_interactions(features, endpoints)], axis=1)

def endpoint_cold(df, endpoint, label="target", old_col="fold", n_splits=5, random_state=42):
    df = df.copy()

    sgkf = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )

    for fold, (_, val_idx) in enumerate(sgkf.split(df, df[label], groups=df[endpoint])):
        df.iloc[val_idx, df.columns.get_loc(old_col)] = fold

    return df