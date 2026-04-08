"""Evaluation utilities for baselines."""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .metrics import compute_classification_metrics, per_class_f1, confusion_matrix_to_df


def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    class_names: list,
    return_predictions: bool = True,
) -> tuple[dict, Optional[pd.DataFrame], Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Evaluate model on a dataloader.
    Returns: (metrics_dict, predictions_df, y_true, y_prob)
    """
    model.eval()
    all_preds = []
    all_probs = []
    all_labels = []
    all_indices = []

    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(loader):
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            for i in range(len(labels)):
                all_indices.append(batch_idx * loader.batch_size + i)

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_prob = np.array(all_probs)

    labels_range = list(range(num_classes))
    metrics = compute_classification_metrics(
        y_true, y_pred, y_prob if num_classes == 2 else None, labels=labels_range
    )

    preds_df = None
    if return_predictions:
        preds_df = pd.DataFrame({
            "idx": all_indices,
            "true": y_true,
            "pred": y_pred,
            "true_label": [class_names[i] for i in y_true],
            "pred_label": [class_names[i] for i in y_pred],
        })
        for c in range(num_classes):
            preds_df[f"prob_{class_names[c]}"] = y_prob[:, c]
        preds_df["max_prob"] = y_prob.max(axis=1)
        preds_df["correct"] = y_true == y_pred

    return metrics, preds_df, y_true, y_prob


def evaluate_multitask(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    stain_class_names: list,
    region_class_names: list,
) -> tuple[dict, dict, pd.DataFrame, pd.DataFrame]:
    """
    Evaluate multi-task model. Returns (stain_metrics, region_metrics, stain_preds_df, region_preds_df).
    """
    model.eval()
    all_stain_preds, all_stain_probs, all_stain_labels = [], [], []
    all_region_preds, all_region_probs, all_region_labels = [], [], []

    with torch.no_grad():
        for images, stain_labels, region_labels, _ in loader:
            images = images.to(device)
            stain_logits, region_logits = model(images)
            stain_probs = torch.softmax(stain_logits, dim=1)
            region_probs = torch.softmax(region_logits, dim=1)
            all_stain_preds.extend(stain_logits.argmax(1).cpu().numpy())
            all_stain_probs.extend(stain_probs.cpu().numpy())
            all_stain_labels.extend(stain_labels.cpu().numpy())
            all_region_preds.extend(region_logits.argmax(1).cpu().numpy())
            all_region_probs.extend(region_probs.cpu().numpy())
            all_region_labels.extend(region_labels.cpu().numpy())

    y_stain_true = np.array(all_stain_labels)
    y_stain_pred = np.array(all_stain_preds)
    y_stain_prob = np.array(all_stain_probs)
    y_region_true = np.array(all_region_labels)
    y_region_pred = np.array(all_region_preds)
    y_region_prob = np.array(all_region_probs)

    stain_metrics = compute_classification_metrics(
        y_stain_true, y_stain_pred, labels=list(range(len(stain_class_names)))
    )
    region_metrics = compute_classification_metrics(
        y_region_true, y_region_pred, y_region_prob, labels=list(range(len(region_class_names)))
    )

    stain_preds = pd.DataFrame({
        "true": y_stain_true, "pred": y_stain_pred,
        "true_label": [stain_class_names[i] for i in y_stain_true],
        "pred_label": [stain_class_names[i] for i in y_stain_pred],
        "max_prob": y_stain_prob.max(axis=1), "correct": y_stain_true == y_stain_pred,
    })
    region_preds = pd.DataFrame({
        "true": y_region_true, "pred": y_region_pred,
        "true_label": [region_class_names[i] for i in y_region_true],
        "pred_label": [region_class_names[i] for i in y_region_pred],
        "max_prob": y_region_prob.max(axis=1), "correct": y_region_true == y_region_pred,
    })
    for c in range(len(stain_class_names)):
        stain_preds[f"prob_{stain_class_names[c]}"] = y_stain_prob[:, c]
    for c in range(len(region_class_names)):
        region_preds[f"prob_{region_class_names[c]}"] = y_region_prob[:, c]

    return stain_metrics, region_metrics, stain_preds, region_preds


def evaluate_fusion(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    stain_class_names: list,
    region_class_names: list,
) -> tuple[dict, dict, pd.DataFrame, pd.DataFrame]:
    """
    Evaluate fusion (multimodal) model.
    Loader yields (images, metadata, stain_labels, region_labels, _).
    Returns (stain_metrics, region_metrics, stain_preds_df, region_preds_df).
    """
    model.eval()
    all_stain_preds, all_stain_probs, all_stain_labels = [], [], []
    all_region_preds, all_region_probs, all_region_labels = [], [], []

    with torch.no_grad():
        for batch in loader:
            images = batch[0].to(device)
            metadata = batch[1].to(device)
            stain_labels = batch[2]
            region_labels = batch[3]

            stain_logits, region_logits = model(images, metadata)
            stain_probs = torch.softmax(stain_logits, dim=1)
            region_probs = torch.softmax(region_logits, dim=1)
            all_stain_preds.extend(stain_logits.argmax(1).cpu().numpy())
            all_stain_probs.extend(stain_probs.cpu().numpy())
            all_stain_labels.extend(stain_labels.cpu().numpy())
            all_region_preds.extend(region_logits.argmax(1).cpu().numpy())
            all_region_probs.extend(region_probs.cpu().numpy())
            all_region_labels.extend(region_labels.cpu().numpy())

    y_stain_true = np.array(all_stain_labels)
    y_stain_pred = np.array(all_stain_preds)
    y_stain_prob = np.array(all_stain_probs)
    y_region_true = np.array(all_region_labels)
    y_region_pred = np.array(all_region_preds)
    y_region_prob = np.array(all_region_probs)

    stain_metrics = compute_classification_metrics(
        y_stain_true, y_stain_pred, labels=list(range(len(stain_class_names)))
    )
    region_metrics = compute_classification_metrics(
        y_region_true, y_region_pred, y_region_prob, labels=list(range(len(region_class_names)))
    )

    stain_preds = pd.DataFrame({
        "true": y_stain_true, "pred": y_stain_pred,
        "true_label": [stain_class_names[i] for i in y_stain_true],
        "pred_label": [stain_class_names[i] for i in y_stain_pred],
        "max_prob": y_stain_prob.max(axis=1), "correct": y_stain_true == y_stain_pred,
    })
    region_preds = pd.DataFrame({
        "true": y_region_true, "pred": y_region_pred,
        "true_label": [region_class_names[i] for i in y_region_true],
        "pred_label": [region_class_names[i] for i in y_region_pred],
        "max_prob": y_region_prob.max(axis=1), "correct": y_region_true == y_region_pred,
    })
    for c in range(len(stain_class_names)):
        stain_preds[f"prob_{stain_class_names[c]}"] = y_stain_prob[:, c]
    for c in range(len(region_class_names)):
        region_preds[f"prob_{region_class_names[c]}"] = y_region_prob[:, c]

    return stain_metrics, region_metrics, stain_preds, region_preds


def save_evaluation_outputs(
    metrics: dict,
    preds_df: pd.DataFrame,
    cm: np.ndarray,
    class_names: list,
    output_dir: Path,
    prefix: str,
    save_cm: bool = True,
) -> None:
    """Save predictions and optionally confusion matrix."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    preds_df.to_csv(output_dir / f"{prefix}_predictions.csv", index=False)
    if save_cm:
        cm_df = confusion_matrix_to_df(cm, class_names)
        cm_df.to_csv(output_dir / f"{prefix}_confusion_matrix.csv")
