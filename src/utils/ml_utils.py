
import numpy as np

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
)


def evaluate_binary(y_true, y_score, threshold=0.5):
    """
    y_true: Ground-truth binary labels (0 or 1), shape [N].
    y_score: Predicted probabilities for the positive class, shape [N].
    threshold: Cutoff for converting probabilities to binary predictions.
    """
    y_true = np.asarray(y_true).ravel()
    y_score = np.asarray(y_score).ravel()

    if len(y_true) != len(y_score):
        raise ValueError("y_true and y_score must have the same length")

    if set(np.unique(y_true)) != {0, 1}:
        raise ValueError("Evaluation requires both binary classes: 0 and 1")

    if not np.isfinite(y_score).all():
        raise ValueError("y_score contains NaN or infinite values")

    # Convert probabilities to predicted classes.
    y_pred = (y_score >= threshold).astype(int)

    # Order the confusion matrix by labels [0, 1].
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    return {
        # Threshold-independent metrics
        "AUROC": roc_auc_score(y_true, y_score),
        "AP": average_precision_score(y_true, y_score),

        # Threshold-dependent metrics
        "Accuracy": accuracy_score(y_true, y_pred),
        "Balanced_Accuracy": balanced_accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "Specificity": tn / (tn + fp),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "MCC": matthews_corrcoef(y_true, y_pred),

        # Raw counts
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
    }

def get_train_test_split(X, y, pairs, fold_id):
    test_mask = (pairs["fold"] == fold_id).to_numpy()

    X_train = X[~test_mask]
    y_train = y[~test_mask]

    X_test = X[test_mask]
    y_test = y[test_mask]

    return X_train, y_train, X_test, y_test, test_mask


import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.metrics import (
    roc_curve,
    precision_recall_curve,
    roc_auc_score,
    average_precision_score,
)


def plot_curves(y_true, y_score, save_dir=None, title=None):
    y_true = np.asarray(y_true).ravel()
    y_score = np.asarray(y_score).ravel()

    auroc = roc_auc_score(y_true, y_score)
    ap = average_precision_score(y_true, y_score)
    color = cmap(0.0)
    title_prefix = f"{title}\n" if title else ""

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

    # 1. ROC curve
    fpr, tpr, _ = roc_curve(y_true, y_score)

    fig, ax = plt.subplots(figsize=(6.5, 4))

    ax.plot(fpr, tpr, color=color, label=f"AUROC = {auroc:.3f}")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.45, label="Random")

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{title_prefix}ROC Curve")
    ax.legend()

    fig.tight_layout()

    if save_dir is not None:
        fig.savefig(save_dir / "roc.svg", dpi=200)

    plt.show()
    plt.close(fig)

    # 2. Precision-Recall curve
    precision, recall, _ = precision_recall_curve(
        y_true, y_score
    )

    prevalence = y_true.mean()

    fig, ax = plt.subplots(figsize=(6.5, 4))

    ax.step(recall, precision, where="post", color=color,
            label=f"AP = {ap:.3f}")
    ax.axhline(prevalence, color="gray", linestyle="--", alpha=0.6,
               label=f"Baseline = {prevalence:.3f}")

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"{title_prefix}Precision-Recall Curve")
    ax.legend()

    fig.tight_layout()

    if save_dir is not None:
        fig.savefig(save_dir / "pr.svg", dpi=200)

    plt.show()
    plt.close(fig)

from matplotlib.colors import LinearSegmentedColormap

cmap = LinearSegmentedColormap.from_list(
    "custom_blue",
    ["#66eeff", "#002266"]
)

def plot_cv_curves(predictions, show_folds=False, save_dir=None, title=None):
    """
    predictions:
        {
            "model_name": [(y_true, y_score), ...],
            ...
        }
    """
    fig_roc, ax_roc = plt.subplots(figsize=(6, 4.5))
    fig_pr, ax_pr = plt.subplots(figsize=(6, 4.5))

    baseline = None

    colors = cmap(np.linspace(0, 1, len(predictions)))

    for i, (name, folds) in enumerate(predictions.items()):
        color = colors[i]

        # Compute metrics for each fold.
        roc_scores = []
        ap_scores = []
        all_y = []
        all_scores = []

        for y_true, y_score in folds:
            y_true = np.asarray(y_true).ravel()
            y_score = np.asarray(y_score).ravel()

            all_y.append(y_true)
            all_scores.append(y_score)

            roc_scores.append(roc_auc_score(y_true, y_score))
            ap_scores.append(average_precision_score(y_true, y_score))

            if show_folds:
                fpr, tpr, _ = roc_curve(y_true, y_score)
                precision, recall, _ = precision_recall_curve(
                    y_true, y_score
                )

                ax_roc.plot(fpr, tpr, color=color, alpha=0.18)
                ax_pr.step(recall, precision,
                           color=color, alpha=0.18)

        # Pool test predictions across all folds.
        y_all = np.concatenate(all_y)
        score_all = np.concatenate(all_scores)

        if baseline is None:
            baseline = y_all.mean()

        fpr, tpr, _ = roc_curve(y_all, score_all)
        precision, recall, _ = precision_recall_curve(
            y_all, score_all
        )

        roc_mean = np.mean(roc_scores)
        roc_std = np.std(roc_scores, ddof=1) if len(folds) > 1 else 0

        ap_mean = np.mean(ap_scores)
        ap_std = np.std(ap_scores, ddof=1) if len(folds) > 1 else 0

        ax_roc.plot(
            fpr, tpr,
            color=color, linewidth=2.2,
            label=f"{name}: {roc_mean:.3f} ± {roc_std:.3f}"
        )

        ax_pr.step(
            recall, precision,
            color=color, linewidth=2.2,
            label=f"{name}: {ap_mean:.3f} ± {ap_std:.3f}"
        )

    # Reference baselines
    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.45)
    ax_pr.axhline(baseline, color="gray",
                  linestyle="--", alpha=0.6)

    title_prefix = f"{title}\n" if title else ""

    ax_roc.set(
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        title=f"{title_prefix}ROC Curve (OOF)"
    )
    ax_pr.set(
        xlabel="Recall",
        ylabel="Precision",
        title=f"{title_prefix}Precision-Recall Curve (OOF)"
    )

    ax_roc.legend(title="Mean AUROC ± SD", fontsize=9)
    ax_pr.legend(title="Mean AP ± SD", fontsize=9)

    fig_roc.tight_layout()
    fig_pr.tight_layout()

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        fig_roc.savefig(save_dir / "roc.svg", bbox_inches="tight")
        fig_pr.savefig(save_dir / "pr.svg", bbox_inches="tight")

    plt.show()
    plt.close(fig_roc)
    plt.close(fig_pr)
