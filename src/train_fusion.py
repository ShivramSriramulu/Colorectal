"""Training loop for multimodal fusion multi-task model."""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from .fusion_models import build_fusion_multitask_resnet50
from .metrics import compute_classification_metrics


def train_epoch_fusion(
    model: nn.Module,
    loader: DataLoader,
    criterion_stain: nn.Module,
    criterion_region: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    lambda_stain: float = 1.0,
    lambda_region: float = 1.0,
) -> tuple[float, float, float]:
    """One training epoch. Returns (avg_loss, stain_acc, region_acc)."""
    model.train()
    total_loss = 0.0
    stain_correct = 0
    region_correct = 0
    total = 0

    for batch in loader:
        images = batch[0].to(device)
        metadata = batch[1].to(device)
        stain_labels = batch[2].to(device)
        region_labels = batch[3].to(device)

        optimizer.zero_grad()
        stain_logits, region_logits = model(images, metadata)

        loss_stain = criterion_stain(stain_logits, stain_labels)
        loss_region = criterion_region(region_logits, region_labels)
        loss = lambda_stain * loss_stain + lambda_region * loss_region

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        stain_correct += (stain_logits.argmax(1) == stain_labels).sum().item()
        region_correct += (region_logits.argmax(1) == region_labels).sum().item()
        total += stain_labels.size(0)

    n = len(loader)
    return total_loss / n, stain_correct / total, region_correct / total


def validate_fusion(
    model: nn.Module,
    loader: DataLoader,
    criterion_stain: nn.Module,
    criterion_region: nn.Module,
    device: torch.device,
    num_stain_classes: int = 7,
    num_region_classes: int = 2,
) -> tuple[float, dict, dict]:
    """Validation pass. Returns (avg_loss, stain_metrics, region_metrics)."""
    model.eval()
    total_loss = 0.0
    all_stain_preds = []
    all_stain_labels = []
    all_region_preds = []
    all_region_labels = []
    all_region_probs = []

    with torch.no_grad():
        for batch in loader:
            images = batch[0].to(device)
            metadata = batch[1].to(device)
            stain_labels = batch[2].to(device)
            region_labels = batch[3].to(device)

            stain_logits, region_logits = model(images, metadata)
            loss_stain = criterion_stain(stain_logits, stain_labels)
            loss_region = criterion_region(region_logits, region_labels)
            loss = loss_stain + loss_region
            total_loss += loss.item()

            all_stain_preds.extend(stain_logits.argmax(1).cpu().numpy())
            all_stain_labels.extend(stain_labels.cpu().numpy())
            all_region_preds.extend(region_logits.argmax(1).cpu().numpy())
            all_region_labels.extend(region_labels.cpu().numpy())
            probs = torch.softmax(region_logits, dim=1)
            all_region_probs.extend(probs.cpu().numpy())

    y_stain_true = np.array(all_stain_labels)
    y_stain_pred = np.array(all_stain_preds)
    y_region_true = np.array(all_region_labels)
    y_region_pred = np.array(all_region_preds)
    y_region_prob = np.array(all_region_probs)

    stain_metrics = compute_classification_metrics(
        y_stain_true, y_stain_pred, labels=list(range(num_stain_classes))
    )
    region_metrics = compute_classification_metrics(
        y_region_true, y_region_pred, y_prob=y_region_prob, labels=list(range(num_region_classes))
    )

    return total_loss / len(loader), stain_metrics, region_metrics


def train_fusion(
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    meta_dim: int = 33,
    lambda_stain: float = 1.0,
    lambda_region: float = 1.0,
    epochs: int = 20,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    early_stop_patience: int = 5,
    checkpoint_path: Optional[Path] = None,
    history_path: Optional[Path] = None,
) -> tuple[nn.Module, pd.DataFrame]:
    """
    Full training loop for fusion model.
    Saves best checkpoint by mean of stain_macro_f1 and region_macro_f1.
    """
    model = build_fusion_multitask_resnet50(meta_dim=meta_dim, pretrained=True)
    model = model.to(device)
    criterion_stain = nn.CrossEntropyLoss()
    criterion_region = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    best_score = 0.0
    best_epoch = 0
    patience_counter = 0
    history = []

    for epoch in range(epochs):
        train_loss, train_stain_acc, train_region_acc = train_epoch_fusion(
            model, train_loader, criterion_stain, criterion_region,
            optimizer, device, lambda_stain, lambda_region,
        )
        val_loss, stain_metrics, region_metrics = validate_fusion(
            model, val_loader, criterion_stain, criterion_region, device,
        )
        val_stain_f1 = stain_metrics["macro_f1"]
        val_region_f1 = region_metrics["macro_f1"]
        mean_f1 = (val_stain_f1 + val_region_f1) / 2
        scheduler.step(mean_f1)

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_stain_acc": train_stain_acc,
            "train_region_acc": train_region_acc,
            "val_loss": val_loss,
            "val_stain_acc": stain_metrics["accuracy"],
            "val_stain_macro_f1": val_stain_f1,
            "val_region_acc": region_metrics["accuracy"],
            "val_region_macro_f1": val_region_f1,
            "val_region_roc_auc": region_metrics.get("roc_auc"),
            "val_mean_f1": mean_f1,
        })

        if mean_f1 > best_score:
            best_score = mean_f1
            best_epoch = epoch + 1
            patience_counter = 0
            if checkpoint_path:
                torch.save({
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_mean_f1": mean_f1,
                    "val_stain_f1": val_stain_f1,
                    "val_region_f1": val_region_f1,
                }, checkpoint_path)
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

    history_df = pd.DataFrame(history)
    if history_path:
        history_df.to_csv(history_path, index=False)

    if checkpoint_path and checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])

    return model, history_df
