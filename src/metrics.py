"""Metrics for classification evaluation."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
    labels: list | None = None,
) -> dict:
    """
    Compute accuracy, macro precision, macro recall, macro F1, confusion matrix.
    For binary: also ROC-AUC and PR-AUC if y_prob provided.
    """
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    metrics = {
        "accuracy": float(acc),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "confusion_matrix": cm,
    }

    if y_prob is not None and len(np.unique(y_true)) == 2:
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob[:, 1]))
        except Exception:
            metrics["roc_auc"] = None
        try:
            metrics["pr_auc"] = float(average_precision_score(y_true, y_prob[:, 1]))
        except Exception:
            metrics["pr_auc"] = None

    return metrics


def per_class_f1(y_true: np.ndarray, y_pred: np.ndarray, class_names: list) -> pd.DataFrame:
    """Compute per-class precision, recall, F1."""
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(class_names)), zero_division=0
    )
    return pd.DataFrame({
        "class": class_names,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support,
    })


def confusion_matrix_to_df(cm: np.ndarray, class_names: list) -> pd.DataFrame:
    """Convert confusion matrix to DataFrame with row/col labels."""
    return pd.DataFrame(cm, index=class_names, columns=class_names)
