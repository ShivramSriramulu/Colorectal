"""Repeated-seed experiment runner for CRC-ICM-v1 stability analysis."""

import json
import random
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .config import OUTPUTS_DIR
from .dataset import ImageOnlyDataset, MultiTaskDataset, MultimodalMultiTaskDataset
from .metadata import MetadataPreprocessor
from .transforms import get_train_transforms, get_eval_transforms
from .train_baseline import train_baseline
from .train_multitask import train_multitask
from .train_fusion import train_fusion
from .evaluate import evaluate_model, evaluate_multitask, evaluate_fusion
from .metrics import per_class_f1


def set_seed(seed: int) -> torch.Generator:
    """Set all random seeds and return a generator for DataLoader."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    return torch.Generator().manual_seed(seed)


def run_single_task_stain(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    root: Path,
    stain_map: dict,
    stain_labels: list,
    device: torch.device,
    seed: int,
    out_dir: Path,
    epochs: int = 20,
    batch_size: int = 32,
) -> dict:
    """Run single-task stain baseline. Uses CT/IM only for fair comparison."""
    set_seed(seed)
    g = torch.Generator().manual_seed(seed)

    train_ds = ImageOnlyDataset(train_df, root, "stain", stain_map, get_train_transforms())
    val_ds = ImageOnlyDataset(val_df, root, "stain", stain_map, get_eval_transforms())
    test_ds = ImageOnlyDataset(test_df, root, "stain", stain_map, get_eval_transforms())
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, generator=g)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    ckpt_path = out_dir / "best_stain.pt"
    hist_path = out_dir / "stain_history.csv"
    model, history = train_baseline(
        train_loader, val_loader, num_classes=7, class_names=stain_labels,
        device=device, epochs=epochs, early_stop_patience=5,
        checkpoint_path=ckpt_path, history_path=hist_path,
    )
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    _, preds_df, y_true, y_prob = evaluate_model(
        model, test_loader, device, 7, stain_labels, return_predictions=True
    )
    val_metrics, _, _, _ = evaluate_model(model, val_loader, device, 7, stain_labels, return_predictions=False)

    per_class = per_class_f1(y_true, preds_df["pred"].values, stain_labels)
    cd3_row = per_class[per_class["class"] == "CD3"].iloc[0]
    best_epoch = int(history.loc[history["val_macro_f1"].idxmax(), "epoch"])

    history.to_csv(hist_path, index=False)
    preds_df.to_csv(out_dir / "stain_test_predictions.csv", index=False)
    per_class.to_csv(out_dir / "stain_per_class_f1.csv", index=False)

    return {
        "model": "single_task_stain",
        "seed": seed,
        "val_acc": val_metrics["accuracy"],
        "val_f1": val_metrics["macro_f1"],
        "test_acc": preds_df["correct"].mean(),
        "test_f1": per_class["f1"].mean(),
        "cd3_precision": cd3_row["precision"],
        "cd3_recall": cd3_row["recall"],
        "cd3_f1": cd3_row["f1"],
        "region_roc_auc": None,
        "best_epoch": best_epoch,
    }


def run_multi_task(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    root: Path,
    stain_map: dict,
    region_primary_map: dict,
    region_secondary_map: dict,
    stain_labels: list,
    region_labels: list,
    device: torch.device,
    seed: int,
    out_dir: Path,
    epochs: int = 20,
    batch_size: int = 32,
) -> dict:
    """Run image-only multi-task model."""
    set_seed(seed)
    g = torch.Generator().manual_seed(seed)

    train_ds = MultiTaskDataset(train_df, root, stain_map, region_primary_map, region_secondary_map, get_train_transforms())
    val_ds = MultiTaskDataset(val_df, root, stain_map, region_primary_map, region_secondary_map, get_eval_transforms())
    test_ds = MultiTaskDataset(test_df, root, stain_map, region_primary_map, region_secondary_map, get_eval_transforms())
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, generator=g)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    ckpt_path = out_dir / "best_multitask.pt"
    hist_path = out_dir / "multitask_history.csv"
    model, history = train_multitask(
        train_loader, val_loader, device, lambda_stain=1.0, lambda_region=1.0,
        epochs=epochs, early_stop_patience=5,
        checkpoint_path=ckpt_path, history_path=hist_path,
    )
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    s_val, r_val, _, _ = evaluate_multitask(model, val_loader, device, stain_labels, region_labels)
    s_test, r_test, sp_test, rp_test = evaluate_multitask(model, test_loader, device, stain_labels, region_labels)

    per_class = per_class_f1(sp_test["true"].values, sp_test["pred"].values, stain_labels)
    cd3_row = per_class[per_class["class"] == "CD3"].iloc[0]
    best_epoch = int(history.loc[history["val_mean_f1"].idxmax(), "epoch"])

    history.to_csv(hist_path, index=False)
    per_class.to_csv(out_dir / "multitask_per_class_f1.csv", index=False)

    return {
        "model": "multi_task",
        "seed": seed,
        "val_stain_acc": s_val["accuracy"],
        "val_stain_f1": s_val["macro_f1"],
        "val_region_acc": r_val["accuracy"],
        "val_region_f1": r_val["macro_f1"],
        "val_region_roc": r_val.get("roc_auc"),
        "test_stain_acc": s_test["accuracy"],
        "test_stain_f1": s_test["macro_f1"],
        "test_region_acc": r_test["accuracy"],
        "test_region_f1": r_test["macro_f1"],
        "test_region_roc": r_test.get("roc_auc"),
        "cd3_precision": cd3_row["precision"],
        "cd3_recall": cd3_row["recall"],
        "cd3_f1": cd3_row["f1"],
        "best_epoch": best_epoch,
    }


def run_fusion(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    root: Path,
    preprocessor: MetadataPreprocessor,
    stain_map: dict,
    region_primary_map: dict,
    region_secondary_map: dict,
    stain_labels: list,
    region_labels: list,
    device: torch.device,
    seed: int,
    out_dir: Path,
    epochs: int = 20,
    batch_size: int = 32,
) -> dict:
    """Run fusion multi-task model."""
    set_seed(seed)
    g = torch.Generator().manual_seed(seed)

    all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    patient_df = all_df.drop_duplicates(subset=["patient_id"]).reset_index(drop=True)
    metadata_matrix = preprocessor.transform(patient_df)
    patient_to_meta_idx = {str(pid): i for i, pid in enumerate(patient_df["patient_id"])}
    meta_dim = preprocessor.n_features_

    train_ds = MultimodalMultiTaskDataset(
        train_df, root, metadata_matrix, patient_to_meta_idx,
        stain_map, region_primary_map, region_secondary_map, get_train_transforms()
    )
    val_ds = MultimodalMultiTaskDataset(
        val_df, root, metadata_matrix, patient_to_meta_idx,
        stain_map, region_primary_map, region_secondary_map, get_eval_transforms()
    )
    test_ds = MultimodalMultiTaskDataset(
        test_df, root, metadata_matrix, patient_to_meta_idx,
        stain_map, region_primary_map, region_secondary_map, get_eval_transforms()
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, generator=g)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    ckpt_path = out_dir / "best_fusion.pt"
    hist_path = out_dir / "fusion_history.csv"
    model, history = train_fusion(
        train_loader, val_loader, device, meta_dim=meta_dim,
        lambda_stain=1.5, lambda_region=1.0,
        epochs=epochs, early_stop_patience=5,
        checkpoint_path=ckpt_path, history_path=hist_path,
    )
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])

    s_val, r_val, _, _ = evaluate_fusion(model, val_loader, device, stain_labels, region_labels)
    s_test, r_test, sp_test, rp_test = evaluate_fusion(model, test_loader, device, stain_labels, region_labels)

    per_class = per_class_f1(sp_test["true"].values, sp_test["pred"].values, stain_labels)
    cd3_row = per_class[per_class["class"] == "CD3"].iloc[0]
    best_epoch = int(history.loc[history["val_mean_f1"].idxmax(), "epoch"])

    history.to_csv(hist_path, index=False)
    per_class.to_csv(out_dir / "fusion_per_class_f1.csv", index=False)

    return {
        "model": "fusion",
        "seed": seed,
        "val_stain_acc": s_val["accuracy"],
        "val_stain_f1": s_val["macro_f1"],
        "val_region_acc": r_val["accuracy"],
        "val_region_f1": r_val["macro_f1"],
        "val_region_roc": r_val.get("roc_auc"),
        "test_stain_acc": s_test["accuracy"],
        "test_stain_f1": s_test["macro_f1"],
        "test_region_acc": r_test["accuracy"],
        "test_region_f1": r_test["macro_f1"],
        "test_region_roc": r_test.get("roc_auc"),
        "cd3_precision": cd3_row["precision"],
        "cd3_recall": cd3_row["recall"],
        "cd3_f1": cd3_row["f1"],
        "best_epoch": best_epoch,
    }


def run_repeated_seed_experiment(
    root: Path,
    seeds: list[int] = [42, 52, 62],
    epochs: int = 20,
    output_dir: Optional[Path] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Run all models with all seeds. Returns (summary_df, per_class_df, cd3_df, comparison_df).
    """
    output_dir = output_dir or root / "outputs" / "repeated_seed"
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(root / "outputs" / "train_dataset.csv")
    val_df = pd.read_csv(root / "outputs" / "val_dataset.csv")
    test_df = pd.read_csv(root / "outputs" / "test_dataset.csv")
    for d in [train_df, val_df, test_df]:
        d["patient_id"] = d["patient_id"].astype(str)

    with open(root / "outputs" / "label_maps.json") as f:
        lm = json.load(f)
    stain_labels = lm["stain_labels"]
    region_primary_labels = lm["region_primary_labels"]
    stain_map = lm["stain"]
    region_primary_map = lm["region_primary"]
    region_secondary_map = lm["region_secondary"]

    REGION_PRIMARY = ["CT", "IM"]
    train_mt = train_df[train_df["region_label"].isin(REGION_PRIMARY)]
    val_mt = val_df[val_df["region_label"].isin(REGION_PRIMARY)]
    test_mt = test_df[test_df["region_label"].isin(REGION_PRIMARY)]

    train_patients = train_mt.drop_duplicates(subset=["patient_id"])
    preprocessor = MetadataPreprocessor()
    preprocessor.fit(train_patients)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_results = []
    all_per_class = []
    all_cd3 = []

    for seed in seeds:
        seed_dir = output_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        print(f"--- Seed {seed} ---")

        # Single-task stain (CT/IM only for fair comparison)
        st_dir = seed_dir / "single_task_stain"
        st_dir.mkdir(exist_ok=True)
        r = run_single_task_stain(train_mt, val_mt, test_mt, root, stain_map, stain_labels, device, seed, st_dir, epochs)
        all_results.append(r)
        pc = pd.read_csv(st_dir / "stain_per_class_f1.csv")
        pc["model"] = "single_task_stain"
        pc["seed"] = seed
        all_per_class.append(pc)
        all_cd3.append({"model": "single_task_stain", "seed": seed, "precision": r["cd3_precision"], "recall": r["cd3_recall"], "f1": r["cd3_f1"]})
        print(f"  single_task_stain: test F1={r['test_f1']:.4f} CD3 F1={r['cd3_f1']:.4f}")

        # Multi-task
        mt_dir = seed_dir / "multi_task"
        mt_dir.mkdir(exist_ok=True)
        r = run_multi_task(train_mt, val_mt, test_mt, root, stain_map, region_primary_map, region_secondary_map,
                          stain_labels, region_primary_labels, device, seed, mt_dir, epochs)
        all_results.append(r)
        pc = pd.read_csv(mt_dir / "multitask_per_class_f1.csv")
        pc["model"] = "multi_task"
        pc["seed"] = seed
        all_per_class.append(pc)
        all_cd3.append({"model": "multi_task", "seed": seed, "precision": r["cd3_precision"], "recall": r["cd3_recall"], "f1": r["cd3_f1"]})
        print(f"  multi_task: stain F1={r['test_stain_f1']:.4f} region F1={r['test_region_f1']:.4f} CD3 F1={r['cd3_f1']:.4f}")

        # Fusion
        fu_dir = seed_dir / "fusion"
        fu_dir.mkdir(exist_ok=True)
        r = run_fusion(train_mt, val_mt, test_mt, root, preprocessor, stain_map, region_primary_map, region_secondary_map,
                      stain_labels, region_primary_labels, device, seed, fu_dir, epochs)
        all_results.append(r)
        pc = pd.read_csv(fu_dir / "fusion_per_class_f1.csv")
        pc["model"] = "fusion"
        pc["seed"] = seed
        all_per_class.append(pc)
        all_cd3.append({"model": "fusion", "seed": seed, "precision": r["cd3_precision"], "recall": r["cd3_recall"], "f1": r["cd3_f1"]})
        print(f"  fusion: stain F1={r['test_stain_f1']:.4f} region F1={r['test_region_f1']:.4f} CD3 F1={r['cd3_f1']:.4f}")

    # Flatten results for summary
    summary_rows = []
    for r in all_results:
        if r["model"] == "single_task_stain":
            summary_rows.append({
                "model": r["model"], "seed": r["seed"],
                "val_stain_acc": r["val_acc"], "val_stain_f1": r["val_f1"],
                "test_stain_acc": r["test_acc"], "test_stain_f1": r["test_f1"],
                "val_region_acc": None, "val_region_f1": None, "val_region_roc": None,
                "test_region_acc": None, "test_region_f1": None, "test_region_roc": None,
                "cd3_f1": r["cd3_f1"], "best_epoch": r["best_epoch"],
            })
        else:
            summary_rows.append({
                "model": r["model"], "seed": r["seed"],
                "val_stain_acc": r["val_stain_acc"], "val_stain_f1": r["val_stain_f1"],
                "test_stain_acc": r["test_stain_acc"], "test_stain_f1": r["test_stain_f1"],
                "val_region_acc": r["val_region_acc"], "val_region_f1": r["val_region_f1"], "val_region_roc": r["val_region_roc"],
                "test_region_acc": r["test_region_acc"], "test_region_f1": r["test_region_f1"], "test_region_roc": r["test_region_roc"],
                "cd3_f1": r["cd3_f1"], "best_epoch": r["best_epoch"],
            })
    summary_df = pd.DataFrame(summary_rows)

    per_class_df = pd.concat(all_per_class, ignore_index=True)
    cd3_df = pd.DataFrame(all_cd3)

    # Mean ± std comparison
    metrics_to_agg = ["test_stain_acc", "test_stain_f1", "test_region_acc", "test_region_f1", "test_region_roc", "cd3_f1"]
    avail = [c for c in metrics_to_agg if c in summary_df.columns]
    agg = summary_df.groupby("model")[avail].agg(["mean", "std"]).round(4)
    comparison_rows = []
    for model in agg.index:
        for metric in avail:
            try:
                m, s = agg.loc[model, (metric, "mean")], agg.loc[model, (metric, "std")]
            except (KeyError, TypeError):
                continue
            if pd.isna(m):
                continue
            s = s if pd.notna(s) else 0.0
            comparison_rows.append({
                "model": model,
                "metric": metric,
                "mean": m,
                "std": s,
                "mean_std_str": f"{m:.4f} ± {s:.4f}",
            })
    comparison_df = pd.DataFrame(comparison_rows)

    outputs_root = root / "outputs"
    summary_df.to_csv(outputs_root / "repeated_seed_summary.csv", index=False)
    per_class_df.to_csv(outputs_root / "repeated_seed_per_class_f1.csv", index=False)
    cd3_df.to_csv(outputs_root / "repeated_seed_cd3_summary.csv", index=False)
    comparison_df.to_csv(outputs_root / "final_model_comparison_mean_std.csv", index=False)

    return summary_df, per_class_df, cd3_df, comparison_df
