"""Plotting utilities for CRC-ICM-v1 final figures."""

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Default style
plt.rcParams["font.size"] = 10
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["figure.dpi"] = 100


def plot_model_comparison(
    comp_df: pd.DataFrame,
    metrics: list[str] = None,
    labels: dict[str, str] = None,
    out_path: Optional[Path] = None,
) -> plt.Figure:
    """Bar chart: model comparison for selected metrics."""
    if comp_df.empty or "model" not in comp_df.columns:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.text(0.5, 0.5, "No comparison data", ha="center", va="center")
        return fig
    metrics = metrics or comp_df["metric"].unique().tolist()[:5]
    labels = labels or {m: m.replace("_", " ").title() for m in metrics}
    models = comp_df["model"].unique().tolist()
    metric_means = {}
    for m in metrics:
        sub = comp_df[comp_df["metric"] == m]
        if not sub.empty and "mean" in sub.columns:
            metric_means[m] = sub.set_index("model")["mean"].to_dict()
    if not metric_means:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.text(0.5, 0.5, "No comparison data", ha="center", va="center")
        return fig
    x = np.arange(len(models))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (m, means) in enumerate(metric_means.items()):
        vals = [means.get(mod, 0) for mod in models]
        ax.bar(x + i * width, vals, width, label=labels.get(m, m))
    ax.set_xticks(x + width)
    ax.set_xticklabels([m.replace("_", "\n") for m in models], fontsize=9)
    ax.set_ylabel("Score")
    ax.set_title("Model comparison (mean across seeds)")
    ax.legend()
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return fig


def plot_per_class_stain_f1(
    pc_df: pd.DataFrame,
    models: list[str] = None,
    out_path: Optional[Path] = None,
) -> plt.Figure:
    """Bar chart: per-class stain F1 by model (use mean across seeds)."""
    if pc_df.empty or "class" not in pc_df.columns:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.text(0.5, 0.5, "No per-class data", ha="center", va="center")
        return fig
    agg = pc_df.groupby(["model", "class"])["f1"].mean().reset_index()
    models = models or agg["model"].unique().tolist()
    classes = agg["class"].unique().tolist()
    x = np.arange(len(classes))
    width = 0.8 / max(len(models), 1)
    fig, ax = plt.subplots(figsize=(12, 5))
    for i, mod in enumerate(models):
        vals = [agg[(agg["model"] == mod) & (agg["class"] == c)]["f1"].iloc[0] if len(agg[(agg["model"] == mod) & (agg["class"] == c)]) > 0 else 0 for c in classes]
        ax.bar(x + i * width, vals, width, label=mod.replace("_", " "))
    ax.set_xticks(x + width * (len(models) - 1) / 2)
    ax.set_xticklabels(classes)
    ax.set_ylabel("F1")
    ax.set_title("Per-class stain F1 by model (mean across seeds)")
    ax.legend()
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return fig


def plot_cd3_comparison(
    cd3_df: pd.DataFrame,
    out_path: Optional[Path] = None,
) -> plt.Figure:
    """Boxplot or bar: CD3 F1 by model and seed."""
    if cd3_df.empty:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "No CD3 data", ha="center", va="center")
        return fig
    fig, ax = plt.subplots(figsize=(8, 5))
    models = cd3_df["model"].unique()
    data = [cd3_df[cd3_df["model"] == m]["f1"].values for m in models]
    bp = ax.boxplot(data, labels=[m.replace("_", "\n") for m in models], patch_artist=True)
    for patch in bp["boxes"]:
        patch.set_facecolor("lightblue")
    ax.set_ylabel("CD3 F1")
    ax.set_title("CD3 F1 by model (3 seeds)")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return fig


def plot_confusion_matrix(
    cm_df: pd.DataFrame,
    title: str = "Confusion matrix",
    out_path: Optional[Path] = None,
) -> plt.Figure:
    """Heatmap of confusion matrix."""
    if cm_df.empty or cm_df.shape[0] < 2:
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.text(0.5, 0.5, "No CM data", ha="center", va="center")
        return fig
    labels = cm_df.index.tolist()
    vals = cm_df.astype(float).values
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(vals, cmap="Blues")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, int(vals[i, j]), ha="center", va="center", color="black" if vals[i, j] < vals.max() / 2 else "white")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="Count")
    plt.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return fig


def plot_seed_stability_boxplot(
    summary_df: pd.DataFrame,
    metric: str = "test_stain_f1",
    out_path: Optional[Path] = None,
) -> plt.Figure:
    """Boxplot of metric by model across seeds."""
    if summary_df.empty or metric not in summary_df.columns:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        return fig
    valid = summary_df[summary_df[metric].notna()]
    if valid.empty:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.text(0.5, 0.5, "No valid data", ha="center", va="center")
        return fig
    models = valid["model"].unique()
    data = [valid[valid["model"] == m][metric].values for m in models]
    fig, ax = plt.subplots(figsize=(8, 5))
    bp = ax.boxplot(data, labels=[m.replace("_", "\n") for m in models], patch_artist=True)
    for patch in bp["boxes"]:
        patch.set_facecolor("lightgreen")
    ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_title(f"Seed stability: {metric}")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return fig


def plot_confusion_matrix_from_csv(
    csv_path: Path,
    title: str = "Confusion matrix",
    out_path: Optional[Path] = None,
) -> plt.Figure:
    """Load confusion matrix from CSV and plot."""
    df = pd.read_csv(csv_path, index_col=0)
    return plot_confusion_matrix(df, title=title, out_path=out_path)
