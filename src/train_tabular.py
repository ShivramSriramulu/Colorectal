"""Training utilities for metadata-only tabular baselines."""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score,
)

from .metadata import MetadataPreprocessor, load_preprocessor


def train_tabular_stain(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: list,
    model_type: str = "logistic",
    random_state: int = 42,
) -> tuple:
    """
    Train metadata-only stain classifier (7 classes).
    Returns (model, metrics_dict, val_preds_df, test_preds_df).
    """
    if model_type == "logistic":
        model = LogisticRegression(
            max_iter=1000,
            random_state=random_state,
            class_weight="balanced",
            C=1.0,
        )
    elif model_type == "rf" or model_type == "random_forest":
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=random_state,
            class_weight="balanced",
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    model.fit(X_train, y_train)
    y_val_pred = model.predict(X_val)
    y_test_pred = model.predict(X_test)
    y_val_prob = model.predict_proba(X_val) if hasattr(model, "predict_proba") else None
    y_test_prob = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None

    labels = list(range(len(class_names)))
    metrics_val = _compute_metrics(y_val, y_val_pred, y_val_prob, labels, n_classes=7)
    metrics_test = _compute_metrics(y_test, y_test_pred, y_test_prob, labels, n_classes=7)

    val_preds = _build_preds_df(y_val, y_val_pred, y_val_prob, class_names)
    test_preds = _build_preds_df(y_test, y_test_pred, y_test_prob, class_names)

    return model, {"val": metrics_val, "test": metrics_test}, val_preds, test_preds


def train_tabular_region(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: list,
    model_type: str = "logistic",
    random_state: int = 42,
) -> tuple:
    """
    Train metadata-only region classifier (binary CT vs IM).
    Returns (model, metrics_dict, val_preds_df, test_preds_df).
    """
    if model_type == "logistic":
        model = LogisticRegression(
            max_iter=1000,
            random_state=random_state,
            class_weight="balanced",
            C=1.0,
        )
    elif model_type == "rf" or model_type == "random_forest":
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=random_state,
            class_weight="balanced",
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    model.fit(X_train, y_train)
    y_val_pred = model.predict(X_val)
    y_test_pred = model.predict(X_test)
    y_val_prob = model.predict_proba(X_val)
    y_test_prob = model.predict_proba(X_test)

    labels = list(range(len(class_names)))
    metrics_val = _compute_metrics(y_val, y_val_pred, y_val_prob, labels, n_classes=2)
    metrics_test = _compute_metrics(y_test, y_test_pred, y_test_prob, labels, n_classes=2)

    val_preds = _build_preds_df(y_val, y_val_pred, y_val_prob, class_names)
    test_preds = _build_preds_df(y_test, y_test_pred, y_test_prob, class_names)

    return model, {"val": metrics_val, "test": metrics_test}, val_preds, test_preds


def _compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None,
    labels: list,
    n_classes: int,
) -> dict:
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    out = {
        "accuracy": float(acc),
        "macro_precision": float(prec),
        "macro_recall": float(rec),
        "macro_f1": float(f1),
        "confusion_matrix": cm,
    }
    if y_prob is not None and n_classes == 2:
        try:
            out["roc_auc"] = float(roc_auc_score(y_true, y_prob[:, 1]))
        except Exception:
            out["roc_auc"] = None
    return out


def _build_preds_df(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None,
    class_names: list,
) -> pd.DataFrame:
    df = pd.DataFrame({
        "true": y_true,
        "pred": y_pred,
        "true_label": [class_names[i] for i in y_true],
        "pred_label": [class_names[i] for i in y_pred],
        "correct": y_true == y_pred,
    })
    if y_prob is not None:
        df["max_prob"] = y_prob.max(axis=1)
        for c in range(len(class_names)):
            df[f"prob_{class_names[c]}"] = y_prob[:, c]
    return df


def get_feature_importance(
    model,
    feature_names: list,
    model_type: str,
) -> pd.DataFrame:
    """Extract feature importance for tree or linear model."""
    if model_type in ("rf", "random_forest") and hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
    elif model_type == "logistic" and hasattr(model, "coef_"):
        # Use mean absolute coefficient across classes
        imp = np.abs(model.coef_).mean(axis=0)
    else:
        return pd.DataFrame({"feature": feature_names, "importance": [0.0] * len(feature_names)})

    return pd.DataFrame({
        "feature": feature_names,
        "importance": imp,
    }).sort_values("importance", ascending=False)
