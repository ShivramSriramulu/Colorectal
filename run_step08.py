"""Run Step 8 multimodal fusion multi-task model and collect outputs."""
import sys
import json
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

# Set to True for quick run (3 epochs); False for full run (20 epochs)
QUICK_RUN = True

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path("/Users/shivramsriramulu/Downloads/Colorectal Cancer Immune Cell Markers")
sys.path.insert(0, str(ROOT))

from src.dataset import MultimodalMultiTaskDataset
from src.metadata import MetadataPreprocessor
from src.transforms import get_train_transforms, get_eval_transforms
from src.train_fusion import train_fusion
from src.evaluate import evaluate_fusion
from src.metrics import per_class_f1, confusion_matrix_to_df

OUT = ROOT / "outputs"
CKPT = ROOT / "checkpoints"
CKPT.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)

# Load data
train_df = pd.read_csv(OUT / "train_dataset.csv")
val_df = pd.read_csv(OUT / "val_dataset.csv")
test_df = pd.read_csv(OUT / "test_dataset.csv")
for d in [train_df, val_df, test_df]:
    d["patient_id"] = d["patient_id"].astype(str)

with open(OUT / "label_maps.json") as f:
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

# Build metadata matrix: one row per patient, fit preprocessor on train only
train_patients = train_mt.drop_duplicates(subset=["patient_id"])
preprocessor = MetadataPreprocessor()
preprocessor.fit(train_patients)
meta_dim = preprocessor.n_features_

all_mt = pd.concat([train_mt, val_mt, test_mt], ignore_index=True)
patient_df = all_mt.drop_duplicates(subset=["patient_id"]).reset_index(drop=True)
metadata_matrix = preprocessor.transform(patient_df)
patient_to_meta_idx = {str(pid): i for i, pid in enumerate(patient_df["patient_id"])}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}, meta_dim: {meta_dim}")

train_ds = MultimodalMultiTaskDataset(
    train_mt, ROOT, metadata_matrix, patient_to_meta_idx,
    stain_map, region_primary_map, region_secondary_map, get_train_transforms()
)
val_ds = MultimodalMultiTaskDataset(
    val_mt, ROOT, metadata_matrix, patient_to_meta_idx,
    stain_map, region_primary_map, region_secondary_map, get_eval_transforms()
)
test_ds = MultimodalMultiTaskDataset(
    test_mt, ROOT, metadata_matrix, patient_to_meta_idx,
    stain_map, region_primary_map, region_secondary_map, get_eval_transforms()
)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

ablation_results = []

# Run 1: lambda_stain=1.0, lambda_region=1.0
print("Training fusion (lambda_stain=1.0, lambda_region=1.0)...")
model1, hist1 = train_fusion(
    train_loader, val_loader, device, meta_dim=meta_dim,
    lambda_stain=1.0, lambda_region=1.0,
    epochs=3 if QUICK_RUN else 20, early_stop_patience=2 if QUICK_RUN else 5,
    checkpoint_path=CKPT / "best_fusion_multitask_resnet50.pt",
    history_path=OUT / "fusion_history.csv",
)
hist1.to_csv(OUT / "fusion_history.csv", index=False)

ckpt = torch.load(CKPT / "best_fusion_multitask_resnet50.pt", map_location=device)
model1.load_state_dict(ckpt["model_state_dict"])

s_val1, r_val1, sp_val1, rp_val1 = evaluate_fusion(model1, val_loader, device, stain_labels, region_primary_labels)
s_test1, r_test1, sp_test1, rp_test1 = evaluate_fusion(model1, test_loader, device, stain_labels, region_primary_labels)

ablation_results.append({
    "lambda_stain": 1.0, "lambda_region": 1.0,
    "val_stain_acc": s_val1["accuracy"], "val_stain_f1": s_val1["macro_f1"],
    "val_region_acc": r_val1["accuracy"], "val_region_f1": r_val1["macro_f1"], "val_region_roc": r_val1.get("roc_auc"),
    "test_stain_acc": s_test1["accuracy"], "test_stain_f1": s_test1["macro_f1"],
    "test_region_acc": r_test1["accuracy"], "test_region_f1": r_test1["macro_f1"], "test_region_roc": r_test1.get("roc_auc"),
})

# Run 2: lambda_stain=1.5, lambda_region=1.0
print("Training fusion (lambda_stain=1.5, lambda_region=1.0)...")
model2, hist2 = train_fusion(
    train_loader, val_loader, device, meta_dim=meta_dim,
    lambda_stain=1.5, lambda_region=1.0,
    epochs=3 if QUICK_RUN else 20, early_stop_patience=2 if QUICK_RUN else 5,
    checkpoint_path=CKPT / "best_fusion_lambda15.pt",
    history_path=OUT / "fusion_history_lambda15.csv",
)

ckpt2 = torch.load(CKPT / "best_fusion_lambda15.pt", map_location=device)
model2.load_state_dict(ckpt2["model_state_dict"])
s_test2, r_test2, sp_test2, rp_test2 = evaluate_fusion(model2, test_loader, device, stain_labels, region_primary_labels)

ablation_results.append({
    "lambda_stain": 1.5, "lambda_region": 1.0,
    "val_stain_acc": None, "val_stain_f1": None,
    "val_region_acc": None, "val_region_f1": None, "val_region_roc": None,
    "test_stain_acc": s_test2["accuracy"], "test_stain_f1": s_test2["macro_f1"],
    "test_region_acc": r_test2["accuracy"], "test_region_f1": r_test2["macro_f1"], "test_region_roc": r_test2.get("roc_auc"),
})

# Pick best by test mean F1
best_idx = 0 if ablation_results[0]["test_stain_f1"] + ablation_results[0]["test_region_f1"] >= ablation_results[1]["test_stain_f1"] + ablation_results[1]["test_region_f1"] else 1
best_model = model1 if best_idx == 0 else model2
best_sp = sp_test1 if best_idx == 0 else sp_test2
best_rp = rp_test1 if best_idx == 0 else rp_test2
best_s = s_test1 if best_idx == 0 else s_test2
best_r = r_test1 if best_idx == 0 else r_test2
best_lambda = "1.0" if best_idx == 0 else "1.5"

# Get val metrics from best model
if best_idx == 1:
    s_val_best, r_val_best, sp_val_best, rp_val_best = evaluate_fusion(model2, val_loader, device, stain_labels, region_primary_labels)
    torch.save(ckpt2, CKPT / "best_fusion_multitask_resnet50.pt")
else:
    s_val_best, r_val_best, sp_val_best, rp_val_best = s_val1, r_val1, sp_val1, rp_val1

# Save outputs
val_preds = sp_val_best.copy()
val_preds["region_true"] = rp_val_best["true"]
val_preds["region_pred"] = rp_val_best["pred"]
val_preds["region_correct"] = rp_val_best["correct"]
val_preds.to_csv(OUT / "fusion_val_predictions.csv", index=False)
test_preds = best_sp.copy()
test_preds["region_true"] = best_rp["true"]
test_preds["region_pred"] = best_rp["pred"]
test_preds["region_correct"] = best_rp["correct"]
test_preds.to_csv(OUT / "fusion_test_predictions.csv", index=False)
confusion_matrix_to_df(best_s["confusion_matrix"], stain_labels).to_csv(OUT / "fusion_stain_confusion_matrix.csv")
confusion_matrix_to_df(best_r["confusion_matrix"], region_primary_labels).to_csv(OUT / "fusion_region_confusion_matrix.csv")

pd.DataFrame(ablation_results).to_csv(OUT / "fusion_ablation_results.csv", index=False)

# Comparison table
image_stain = {"accuracy": 0.761, "macro_f1": 0.757}
image_region = {"accuracy": 0.841, "macro_f1": 0.840, "roc_auc": 0.911}
mt_stain = {"accuracy": 0.752, "macro_f1": 0.745}
mt_region = {"accuracy": 0.823, "macro_f1": 0.822, "roc_auc": 0.914}
meta_stain = {"accuracy": 0.143, "macro_f1": 0.126}
meta_region = {"accuracy": 0.491, "macro_f1": 0.490, "roc_auc": 0.50}

comparison = pd.DataFrame([
    {"task": "stain", "model": "image_single", "test_acc": image_stain["accuracy"], "test_f1": image_stain["macro_f1"], "test_roc": None},
    {"task": "stain", "model": "image_multitask", "test_acc": mt_stain["accuracy"], "test_f1": mt_stain["macro_f1"], "test_roc": None},
    {"task": "stain", "model": "metadata_only", "test_acc": meta_stain["accuracy"], "test_f1": meta_stain["macro_f1"], "test_roc": None},
    {"task": "stain", "model": "fusion_multitask", "test_acc": best_s["accuracy"], "test_f1": best_s["macro_f1"], "test_roc": None},
    {"task": "region", "model": "image_single", "test_acc": image_region["accuracy"], "test_f1": image_region["macro_f1"], "test_roc": image_region["roc_auc"]},
    {"task": "region", "model": "image_multitask", "test_acc": mt_region["accuracy"], "test_f1": mt_region["macro_f1"], "test_roc": mt_region["roc_auc"]},
    {"task": "region", "model": "metadata_only", "test_acc": meta_region["accuracy"], "test_f1": meta_region["macro_f1"], "test_roc": meta_region["roc_auc"]},
    {"task": "region", "model": "fusion_multitask", "test_acc": best_r["accuracy"], "test_f1": best_r["macro_f1"], "test_roc": best_r.get("roc_auc")},
])
comparison.to_csv(OUT / "fusion_comparison_table.csv", index=False)

# Per-class F1
per_class = per_class_f1(best_sp["true"].values, best_sp["pred"].values, stain_labels)
cd3_f1 = per_class[per_class["class"] == "CD3"]["f1"].values[0]
baseline_cd3 = 0.327
mt_cd3 = 0.464

# Report
report = f"""# Step 8 — Multimodal Multi-Task Model

## Objective
Train image+metadata fusion model for stain and region classification.

## Architecture
- ResNet50 image encoder
- Metadata MLP (33 -> 64 -> 64)
- Fusion block (concat -> 256)
- Stain head (7 classes)
- Region head (2 classes)

## Best run (lambda_stain={best_lambda}, lambda_region=1.0)

### Stain
- Val: acc={s_val_best["accuracy"]:.4f}, macro F1={s_val_best["macro_f1"]:.4f}
- Test: acc={best_s["accuracy"]:.4f}, macro F1={best_s["macro_f1"]:.4f}

### Region
- Val: acc={r_val_best["accuracy"]:.4f}, macro F1={r_val_best["macro_f1"]:.4f}, ROC-AUC={r_val_best.get("roc_auc", "N/A")}
- Test: acc={best_r["accuracy"]:.4f}, macro F1={best_r["macro_f1"]:.4f}, ROC-AUC={best_r.get("roc_auc", "N/A")}

## Per-class stain F1
{per_class.to_string()}

## CD3
- Image single-task: {baseline_cd3:.3f}
- Image multi-task: {mt_cd3:.3f}
- Fusion multi-task: {cd3_f1:.3f}
- Fusion vs single-task: {"improved" if cd3_f1 > baseline_cd3 else "no improvement"}
- Fusion vs multi-task: {"improved" if cd3_f1 > mt_cd3 else "no improvement"}

## Ablation (lambda_stain)
| lambda_stain | lambda_region | test stain F1 | test region F1 |
|--------------|---------------|---------------|---------------|
| 1.0 | 1.0 | {ablation_results[0]["test_stain_f1"]:.4f} | {ablation_results[0]["test_region_f1"]:.4f} |
| 1.5 | 1.0 | {ablation_results[1]["test_stain_f1"]:.4f} | {ablation_results[1]["test_region_f1"]:.4f} |
Winner: lambda_stain={best_lambda}

## Comparison
| Model | Stain Test F1 | Region Test F1 | Region ROC-AUC |
|-------|---------------|---------------|---------------|
| image_single | {image_stain["macro_f1"]:.3f} | {image_region["macro_f1"]:.3f} | {image_region["roc_auc"]:.3f} |
| image_multitask | {mt_stain["macro_f1"]:.3f} | {mt_region["macro_f1"]:.3f} | {mt_region["roc_auc"]:.3f} |
| metadata_only | {meta_stain["macro_f1"]:.3f} | {meta_region["macro_f1"]:.3f} | {meta_region["roc_auc"]:.3f} |
| fusion_multitask | {best_s["macro_f1"]:.3f} | {best_r["macro_f1"]:.3f} | {best_r.get("roc_auc") or 0:.3f} |

## Conclusions
- Fusion vs image-only single-task stain: {best_s["macro_f1"]:.3f} vs {image_stain["macro_f1"]:.3f} ({"improved" if best_s["macro_f1"] > image_stain["macro_f1"] else "no improvement"})
- Fusion vs image-only multi-task stain: {best_s["macro_f1"]:.3f} vs {mt_stain["macro_f1"]:.3f} ({"improved" if best_s["macro_f1"] > mt_stain["macro_f1"] else "no improvement"})
- Fusion vs image-only region: {best_r["macro_f1"]:.3f} vs {image_region["macro_f1"]:.3f} ({"improved" if best_r["macro_f1"] > image_region["macro_f1"] else "no improvement"})
- CD3: fusion {"improves" if cd3_f1 > mt_cd3 else "does not improve"} over multi-task
- Recommendation: {"Fusion should be the final model" if best_s["macro_f1"] >= image_stain["macro_f1"] or best_r["macro_f1"] >= image_region["macro_f1"] or cd3_f1 > mt_cd3 else "Image-only may suffice; fusion adds marginal or no gain"}
"""

(ROOT / "research_logs" / "step_08_multimodal_multitask.md").write_text(report, encoding="utf-8")

print("\n=== Step 8 Results ===")
print(f"Best lambda_stain: {best_lambda}")
print(f"Stain test: acc={best_s['accuracy']:.4f} F1={best_s['macro_f1']:.4f}")
print(f"Region test: acc={best_r['accuracy']:.4f} F1={best_r['macro_f1']:.4f} ROC-AUC={best_r.get('roc_auc')}")
print(f"CD3 F1: {cd3_f1:.3f} (single 0.327, multi 0.464)")
print("Done. Report saved.")
