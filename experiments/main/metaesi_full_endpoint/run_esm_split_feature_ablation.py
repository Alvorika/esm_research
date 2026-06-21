import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


SEED = 42
ROOT = Path(__file__).resolve().parent
DEFAULT_PAIRS = ROOT / "outputs/prepared_dataset_audit/expanded_pairs_1pos_2neg.csv"
DEFAULT_POOLED = ROOT / "outputs/esm2_mean_autogluon_2026-06-09/pooled_protein_embeddings.npz"
DEFAULT_OUT = ROOT / "outputs/esm_split_feature_ablation"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_pooled(path: Path) -> dict[str, np.ndarray]:
    z = np.load(path, allow_pickle=True)
    return {str(pid): emb.astype(np.float32) for pid, emb in zip(z["protein_ids"], z["embeddings"])}


def build_feature_matrices(pairs: pd.DataFrame, pooled: dict[str, np.ndarray], requested: list[str]) -> dict[str, np.ndarray]:
    missing = sorted((set(pairs["E3"].astype(str)) | set(pairs["SUB"].astype(str))) - set(pooled))
    if missing:
        raise ValueError(f"Missing {len(missing)} pooled embeddings, first examples: {missing[:10]}")

    e3 = np.stack([pooled[x] for x in pairs["E3"].astype(str)]).astype(np.float32)
    sub = np.stack([pooled[x] for x in pairs["SUB"].astype(str)]).astype(np.float32)
    out = {}
    if "E3-only" in requested:
        out["E3-only"] = e3
    if "SUB-only" in requested:
        out["SUB-only"] = sub
    if "E3+SUB" in requested:
        out["E3+SUB"] = np.concatenate([e3, sub], axis=1).astype(np.float32)
    if "mvp_full4" in requested:
        out["mvp_full4"] = np.concatenate([e3, sub, np.abs(e3 - sub), e3 * sub], axis=1).astype(np.float32)
    return out


def component_ids(pairs: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    adj = defaultdict(list)
    for e, s in zip(pairs["E3"].astype(str), pairs["SUB"].astype(str)):
        en, sn = f"E:{e}", f"S:{s}"
        adj[en].append(sn)
        adj[sn].append(en)

    seen = set()
    node_to_comp = {}
    comps = []
    for node in list(adj):
        if node in seen:
            continue
        stack = [node]
        seen.add(node)
        nodes = []
        while stack:
            cur = stack.pop()
            nodes.append(cur)
            for nxt in adj[cur]:
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        cid = len(comps)
        comps.append(nodes)
        for n in nodes:
            node_to_comp[n] = cid

    comp = np.array([node_to_comp[f"E:{e}"] for e in pairs["E3"].astype(str)], dtype=np.int64)
    rows = []
    for cid in sorted(set(comp)):
        mask = comp == cid
        rows.append(
            {
                "component_id": cid,
                "n_edges": int(mask.sum()),
                "n_pos": int(pairs.loc[mask, "label"].sum()),
                "n_neg": int(mask.sum() - pairs.loc[mask, "label"].sum()),
                "pos_rate": float(pairs.loc[mask, "label"].mean()),
                "n_e3": int(pairs.loc[mask, "E3"].nunique()),
                "n_sub": int(pairs.loc[mask, "SUB"].nunique()),
            }
        )
    return comp, pd.DataFrame(rows).sort_values("n_edges", ascending=False)


def make_splits(pairs: pd.DataFrame, y: np.ndarray, requested: list[str]) -> tuple[dict[str, list[tuple[np.ndarray, np.ndarray]]], pd.DataFrame]:
    splitters = {}
    if "row" in requested:
        splitters["row"] = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))
    if "E3-cold" in requested:
        splitters["E3-cold"] = list(
            StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(
                np.zeros(len(y)), y, groups=pairs["E3"].astype(str).to_numpy()
            )
        )
    if "SUB-cold" in requested:
        splitters["SUB-cold"] = list(
            StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(
                np.zeros(len(y)), y, groups=pairs["SUB"].astype(str).to_numpy()
            )
        )
    if "both-cold-graph" in requested:
        comp, comp_summary = component_ids(pairs)
        splitters["both-cold-graph"] = list(
            StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(
                np.zeros(len(y)), y, groups=comp
            )
        )
    else:
        _, comp_summary = component_ids(pairs)
    return splitters, comp_summary


def overlap_stats(pairs: pd.DataFrame, train_idx: np.ndarray, val_idx: np.ndarray, split_name: str, fold: int) -> dict:
    tr = pairs.iloc[train_idx]
    va = pairs.iloc[val_idx]
    tr_e3, va_e3 = set(tr["E3"].astype(str)), set(va["E3"].astype(str))
    tr_sub, va_sub = set(tr["SUB"].astype(str)), set(va["SUB"].astype(str))
    tr_pair = set(zip(tr["E3"].astype(str), tr["SUB"].astype(str)))
    va_pair = set(zip(va["E3"].astype(str), va["SUB"].astype(str)))
    return {
        "split": split_name,
        "fold": fold,
        "train_rows": len(train_idx),
        "val_rows": len(val_idx),
        "train_pos": int(tr["label"].sum()),
        "val_pos": int(va["label"].sum()),
        "val_pos_rate": float(va["label"].mean()),
        "train_unique_e3": len(tr_e3),
        "val_unique_e3": len(va_e3),
        "e3_overlap_count": len(tr_e3 & va_e3),
        "e3_val_overlap_fraction": len(tr_e3 & va_e3) / max(len(va_e3), 1),
        "train_unique_sub": len(tr_sub),
        "val_unique_sub": len(va_sub),
        "sub_overlap_count": len(tr_sub & va_sub),
        "sub_val_overlap_fraction": len(tr_sub & va_sub) / max(len(va_sub), 1),
        "train_unique_pairs": len(tr_pair),
        "val_unique_pairs": len(va_pair),
        "pair_overlap_count": len(tr_pair & va_pair),
        "pair_val_overlap_fraction": len(tr_pair & va_pair) / max(len(va_pair), 1),
    }


def valid_binary(y_train: np.ndarray, y_val: np.ndarray) -> bool:
    return np.unique(y_train).size == 2 and np.unique(y_val).size == 2


def fit_predict_lr(X_train, y_train, X_val):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=700, solver="lbfgs", class_weight="balanced", n_jobs=16, random_state=SEED),
    )
    model.fit(X_train, y_train)
    return model.predict_proba(X_val)[:, 1], model


def fit_predict_lgbm(X_train, y_train, X_val):
    model = LGBMClassifier(
        objective="binary",
        n_estimators=220,
        learning_rate=0.04,
        num_leaves=64,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        random_state=SEED,
        n_jobs=8,
        deterministic=True,
        force_col_wise=True,
        verbose=-1,
    )
    model.fit(X_train, y_train)
    return model.predict_proba(X_val)[:, 1], model


class TorchMLP(torch.nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        hidden = min(512, max(128, in_dim // 8))
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_dim, hidden),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.15),
            torch.nn.Linear(hidden, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def fit_predict_mlp(X_train, y_train, X_val, epochs=12):
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X_train).astype(np.float32)
    Xv = scaler.transform(X_val).astype(np.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TorchMLP(Xs.shape[1]).to(device)
    y_t = torch.tensor(y_train.astype(np.float32), device=device)
    pos = max(float(y_train.sum()), 1.0)
    neg = max(float(len(y_train) - y_train.sum()), 1.0)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg / pos, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    X_t = torch.tensor(Xs, device=device)
    batch = 512
    g = torch.Generator(device="cpu").manual_seed(SEED)
    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(Xs), generator=g).to(device)
        for start in range(0, len(Xs), batch):
            idx = order[start : start + batch]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(X_t[idx]), y_t[idx])
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.tensor(Xv, device=device))).detach().cpu().numpy()
    return probs, (scaler, model)


def score_row(y_true, y_prob, **meta) -> dict:
    return {
        **meta,
        "auroc": float(roc_auc_score(y_true, y_prob)),
        "auprc": float(average_precision_score(y_true, y_prob)),
    }


def ensemble_weights_from_holdout(X_train, y_train, feature_name: str) -> np.ndarray:
    if len(y_train) < 100 or np.unique(y_train).size < 2:
        return np.array([1 / 3, 1 / 3, 1 / 3], dtype=np.float32)
    sub_idx, meta_idx = train_test_split(
        np.arange(len(y_train)),
        test_size=0.2,
        stratify=y_train,
        random_state=SEED,
    )
    preds = []
    preds.append(fit_predict_lr(X_train[sub_idx], y_train[sub_idx], X_train[meta_idx])[0])
    preds.append(fit_predict_lgbm(X_train[sub_idx], y_train[sub_idx], X_train[meta_idx])[0])
    # Keep the inner MLP shorter; it only selects ensemble weights.
    preds.append(fit_predict_mlp(X_train[sub_idx], y_train[sub_idx], X_train[meta_idx], epochs=6)[0])
    P = np.vstack(preds)
    y_meta = y_train[meta_idx]
    best = (None, -np.inf)
    grid = np.linspace(0, 1, 11)
    for w0 in grid:
        for w1 in grid:
            if w0 + w1 > 1:
                continue
            w = np.array([w0, w1, 1 - w0 - w1])
            score = roc_auc_score(y_meta, np.dot(w, P))
            if score > best[1]:
                best = (w, score)
    return best[0].astype(np.float32)


def write_summary(out_dir: Path, metrics_path: Path, overlap_path: Path, comp_summary: pd.DataFrame, config: dict):
    metrics = pd.read_csv(metrics_path)
    summary = (
        metrics.groupby(["split", "feature_set", "model"], as_index=False)
        .agg(
            n_folds=("fold", "count"),
            auroc_mean=("auroc", "mean"),
            auroc_sd=("auroc", "std"),
            auprc_mean=("auprc", "mean"),
            auprc_sd=("auprc", "std"),
        )
        .sort_values(["split", "feature_set", "auroc_mean"], ascending=[True, True, False])
    )
    summary.to_csv(out_dir / "esm_feature_split_summary.csv", index=False)
    comp_summary.to_csv(out_dir / "both_cold_component_summary.csv", index=False)
    lines = [
        "# ESM Feature/Split Ablation",
        "",
        f"- Pair table: `{config['pairs_csv']}`",
        f"- Pooled ESM cache: `{config['pooled_npz']}`",
        f"- Pooled cache SHA256: `{config['pooled_sha256']}`",
        "- Feature sets: `E3-only`, `SUB-only`, `E3+SUB`, `mvp_full4=[E3,SUB,abs(E3-SUB),E3*SUB]`.",
        "- Splits: row StratifiedKFold, E3-cold StratifiedGroupKFold, SUB-cold StratifiedGroupKFold, both-cold graph component split.",
        "- Models: LogisticRegression, LightGBM, NeuralNetTorch, WeightedEnsemble_L2.",
        "",
        "## Graph Split Feasibility",
        "",
        f"The bipartite E3/SUB graph has {len(comp_summary)} connected components. "
        f"The largest component contains {int(comp_summary.iloc[0]['n_edges'])}/{config['n_rows']} edges. "
        "Therefore strict both-cold graph CV is feasible only as a highly imbalanced component-heldout split.",
        "",
        "## Best AUROC By Split/Feature",
        "",
        "| Split | Feature | Best model | AUROC mean ± sd | AUPRC mean ± sd |",
        "|---|---|---|---:|---:|",
    ]
    best = summary.sort_values("auroc_mean", ascending=False).groupby(["split", "feature_set"], as_index=False).first()
    for r in best.sort_values(["split", "feature_set"]).itertuples(index=False):
        lines.append(
            f"| {r.split} | {r.feature_set} | {r.model} | "
            f"{r.auroc_mean:.4f} ± {r.auroc_sd:.4f} | {r.auprc_mean:.4f} ± {r.auprc_sd:.4f} |"
        )
    lines += [
        "",
        f"Per-fold metrics: `{metrics_path.name}`",
        f"Overlap stats: `{overlap_path.name}`",
        "Component stats: `both_cold_component_summary.csv`",
        "",
    ]
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs_csv", type=Path, default=DEFAULT_PAIRS)
    ap.add_argument("--pooled_npz", type=Path, default=DEFAULT_POOLED)
    ap.add_argument("--out_dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--feature_sets", nargs="+", default=["E3-only", "SUB-only", "E3+SUB", "mvp_full4"])
    ap.add_argument("--splits", nargs="+", default=["row", "E3-cold", "SUB-cold", "both-cold-graph"])
    args = ap.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    metrics_path = out / "esm_feature_split_per_fold_metrics.csv"
    overlap_path = out / "esm_split_overlap_stats.csv"
    for p in [metrics_path, overlap_path, out / "esm_feature_split_summary.csv", out / "README.md"]:
        if p.exists():
            p.unlink()

    pairs = pd.read_csv(args.pairs_csv)
    pairs["E3"] = pairs["E3"].astype(str)
    pairs["SUB"] = pairs["SUB"].astype(str)
    y = pairs["label"].astype(np.uint8).to_numpy()
    pooled = load_pooled(args.pooled_npz)
    print("building requested ESM feature matrices", flush=True)
    Xs = build_feature_matrices(pairs, pooled, args.feature_sets)
    print("building requested splits", flush=True)
    splits, comp_summary = make_splits(pairs, y, args.splits)

    config = {
        "pairs_csv": str(args.pairs_csv),
        "pooled_npz": str(args.pooled_npz),
        "pooled_sha256": sha256_file(args.pooled_npz),
        "n_rows": len(pairs),
        "n_pos": int(y.sum()),
        "n_neg": int(len(y) - y.sum()),
        "seed": SEED,
    }
    (out / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    metric_rows = []
    overlap_rows = []
    for split_name in args.splits:
        for fold, (train_idx, val_idx) in enumerate(splits[split_name], start=1):
            ov = overlap_stats(pairs, train_idx, val_idx, split_name, fold)
            overlap_rows.append(ov)
            pd.DataFrame(overlap_rows).to_csv(overlap_path, index=False)
            y_train, y_val = y[train_idx], y[val_idx]
            if not valid_binary(y_train, y_val):
                print(f"skip split={split_name} fold={fold}: train/val lacks both classes", flush=True)
                continue
            for feature_name in args.feature_sets:
                X = Xs[feature_name]
                X_train, X_val = X[train_idx], X[val_idx]
                print(f"split={split_name} fold={fold} feature={feature_name}", flush=True)
                preds = {}
                weights = None
                for model_name, fn in [
                    ("LogisticRegression", fit_predict_lr),
                    ("LightGBM", fit_predict_lgbm),
                    ("NeuralNetTorch", fit_predict_mlp),
                ]:
                    print(f"  model={model_name}", flush=True)
                    prob, _ = fn(X_train, y_train, X_val)
                    preds[model_name] = prob
                    row = score_row(
                        y_val,
                        prob,
                        split=split_name,
                        fold=fold,
                        feature_set=feature_name,
                        model=model_name,
                        n_train=len(train_idx),
                        n_val=len(val_idx),
                        n_features=X_train.shape[1],
                        ensemble_weights="",
                    )
                    metric_rows.append(row)
                    pd.DataFrame(metric_rows).to_csv(metrics_path, index=False)
                    print(f"    auroc={row['auroc']:.4f} auprc={row['auprc']:.4f}", flush=True)

                print("  model=WeightedEnsemble_L2", flush=True)
                weights = ensemble_weights_from_holdout(X_train, y_train, feature_name)
                ens = (
                    weights[0] * preds["LogisticRegression"]
                    + weights[1] * preds["LightGBM"]
                    + weights[2] * preds["NeuralNetTorch"]
                )
                row = score_row(
                    y_val,
                    ens,
                    split=split_name,
                    fold=fold,
                    feature_set=feature_name,
                    model="WeightedEnsemble_L2",
                    n_train=len(train_idx),
                    n_val=len(val_idx),
                    n_features=X_train.shape[1],
                    ensemble_weights=f"LR={weights[0]:.2f};LightGBM={weights[1]:.2f};NeuralNetTorch={weights[2]:.2f}",
                )
                metric_rows.append(row)
                pd.DataFrame(metric_rows).to_csv(metrics_path, index=False)
                print(f"    auroc={row['auroc']:.4f} auprc={row['auprc']:.4f} weights={row['ensemble_weights']}", flush=True)

    write_summary(out, metrics_path, overlap_path, comp_summary, config)
    print(f"Done: {out}", flush=True)


if __name__ == "__main__":
    main()
