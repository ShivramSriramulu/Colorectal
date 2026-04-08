"""Run Step 6 multi-task model and collect outputs."""
import sys
import json
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path("/Users/shivramsriramulu/Downloads/Colorectal Cancer Immune Cell Markers")
sys.path.insert(0, str(ROOT))

from src.dataset import MultiTaskDataset
from src.transforms import get_train_transforms, get_eval_transforms
from src.train_multitask import train_multitask
from src.evaluate import evaluate_multitask
from src.metrics import per_class_f1, confusion_matrix_to_df

(ROOT / "checkpoints").mkdir(exist_ok=True)
(ROOT / "outputs").mkdir(exist_ok=True)

# Load data
train_df = pd.read_csv(ROOT / "outputs" / "train_dataset.csv")
val_df = pd.read_csv(ROOT / "outputs" / "val_dataset.csv")
test_df = pd.read_csv(ROOT / "outputs" / "test_dataset.csv")
for d in [train_df, val_df, test_df]:
    d["patient_id"] = d["patient_id"].astype(str)

with open(ROOT / "outputs" / "label_maps.json") as f:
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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

train_ds = MultiTaskDataset(train_mt, ROOT, stain_map, region_primary_map, region_secondary_map, get_train_transforms())
val_ds = MultiTaskDataset(val_mt, ROOT, stain_map, region_primary_map, region_secondary_map, get_eval_transforms())
test_ds = MultiTaskDataset(test_mt, ROOT, stain_map, region_primary_map, region_secondary_map, get_eval_transforms())

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

print("Training multi-task model (3 epochs for quick run)...")
model, history = train_multitask(
    train_loader, val_loader, device,
    lambda_stain=1.0, lambda_region=1.0,
    epochs=3, lr=1e-4, weight_decay=1e-4, early_stop_patience=2,
    checkpoint_path=ROOT / "checkpoints" / "best_multitask_resnet50.pt",
    history_path=ROOT / "outputs" / "multitask_history.csv",
)
history.to_csv(ROOT / "outputs" / "multitask_history.csv", index=False)

print("Evaluating...")
ckpt = torch.load(ROOT / "checkpoints" / "best_multitask_resnet50.pt", map_location=device)
model.load_state_dict(ckpt["model_state_dict"])

s_val, r_val, stain_val_preds, region_val_preds = evaluate_multitask(model, val_loader, device, stain_labels, region_primary_labels)
s_test, r_test, stain_test_preds, region_test_preds = evaluate_multitask(model, test_loader, device, stain_labels, region_primary_labels)

# Save
val_preds = stain_val_preds.copy()
val_preds["region_true"] = region_val_preds["true"]
val_preds["region_pred"] = region_val_preds["pred"]
val_preds["region_correct"] = region_val_preds["correct"]
val_preds.to_csv(ROOT / "outputs" / "multitask_val_predictions.csv", index=False)
test_preds = stain_test_preds.copy()
test_preds["region_true"] = region_test_preds["true"]
test_preds["region_pred"] = region_test_preds["pred"]
test_preds["region_correct"] = region_test_preds["correct"]
test_preds.to_csv(ROOT / "outputs" / "multitask_test_predictions.csv", index=False)
confusion_matrix_to_df(s_test["confusion_matrix"], stain_labels).to_csv(ROOT / "outputs" / "multitask_stain_confusion_matrix.csv")
confusion_matrix_to_df(r_test["confusion_matrix"], region_primary_labels).to_csv(ROOT / "outputs" / "multitask_region_confusion_matrix.csv")

per_class_mt = per_class_f1(stain_test_preds["true"].values, stain_test_preds["pred"].values, stain_labels)

# Comparison table
baseline_stain_val = {"accuracy": 0.709, "macro_f1": 0.693}
baseline_stain_test = {"accuracy": 0.761, "macro_f1": 0.757}
baseline_region_val = {"accuracy": 0.824, "macro_f1": 0.824, "roc_auc": 0.893}
baseline_region_test = {"accuracy": 0.841, "macro_f1": 0.840, "roc_auc": 0.911}

comparison = pd.DataFrame([
    {"task": "stain", "split": "val", "model": "single", "accuracy": baseline_stain_val["accuracy"], "macro_f1": baseline_stain_val["macro_f1"], "roc_auc": None},
    {"task": "stain", "split": "val", "model": "multitask", "accuracy": s_val["accuracy"], "macro_f1": s_val["macro_f1"], "roc_auc": None},
    {"task": "stain", "split": "test", "model": "single", "accuracy": baseline_stain_test["accuracy"], "macro_f1": baseline_stain_test["macro_f1"], "roc_auc": None},
    {"task": "stain", "split": "test", "model": "multitask", "accuracy": s_test["accuracy"], "macro_f1": s_test["macro_f1"], "roc_auc": None},
    {"task": "region", "split": "val", "model": "single", "accuracy": baseline_region_val["accuracy"], "macro_f1": baseline_region_val["macro_f1"], "roc_auc": baseline_region_val["roc_auc"]},
    {"task": "region", "split": "val", "model": "multitask", "accuracy": r_val["accuracy"], "macro_f1": r_val["macro_f1"], "roc_auc": r_val.get("roc_auc")},
    {"task": "region", "split": "test", "model": "single", "accuracy": baseline_region_test["accuracy"], "macro_f1": baseline_region_test["macro_f1"], "roc_auc": baseline_region_test["roc_auc"]},
    {"task": "region", "split": "test", "model": "multitask", "accuracy": r_test["accuracy"], "macro_f1": r_test["macro_f1"], "roc_auc": r_test.get("roc_auc")},
])
comparison.to_csv(ROOT / "outputs" / "multitask_comparison_table.csv", index=False)

# Report
baseline_cd3_f1 = 0.327
mt_cd3_f1 = per_class_mt[per_class_mt["class"] == "CD3"]["f1"].values[0]
cm_mt = s_test["confusion_matrix"]
pairs = [(stain_labels[i], stain_labels[j], int(cm_mt[i,j])) for i in range(7) for j in range(7) if i!=j and cm_mt[i,j]>0]
pairs.sort(key=lambda x: -x[2])

report = f"""# Step 6 — Image-only multi-task

## Val/test accuracy + macro F1 (stain head)
- Val: acc={s_val["accuracy"]:.4f}, macro F1={s_val["macro_f1"]:.4f}
- Test: acc={s_test["accuracy"]:.4f}, macro F1={s_test["macro_f1"]:.4f}

## Val/test accuracy + macro F1 + ROC-AUC (region head)
- Val: acc={r_val["accuracy"]:.4f}, macro F1={r_val["macro_f1"]:.4f}, ROC-AUC={r_val.get("roc_auc", "N/A")}
- Test: acc={r_test["accuracy"]:.4f}, macro F1={r_test["macro_f1"]:.4f}, ROC-AUC={r_test.get("roc_auc", "N/A")}

## Per-class stain F1
{per_class_mt.to_string()}

## CD3 improvement
- Single-task CD3 F1: {baseline_cd3_f1:.3f}
- Multi-task CD3 F1: {mt_cd3_f1:.3f}
- Improved: {mt_cd3_f1 > baseline_cd3_f1}

## Region performance change
- Single-task test: acc={baseline_region_test["accuracy"]:.3f}, F1={baseline_region_test["macro_f1"]:.3f}
- Multi-task test: acc={r_test["accuracy"]:.3f}, F1={r_test["macro_f1"]:.3f}

## Top stain confusions (multi-task)
{chr(10).join(f'- {t} -> {p}: {c}' for t, p, c in pairs[:5])}

## Training curves (3 epochs)
{history.to_string()}

## Key conclusions
- Multi-task vs single-task stain: {s_test["macro_f1"]:.3f} vs {baseline_stain_test["macro_f1"]:.3f}
- Multi-task vs single-task region: {r_test["macro_f1"]:.3f} vs {baseline_region_test["macro_f1"]:.3f}
- CD3: {"improved" if mt_cd3_f1 > baseline_cd3_f1 else "no improvement"}
"""

(ROOT / "research_logs" / "step_06_image_only_multitask.md").write_text(report, encoding="utf-8")
print("\n=== Step 6 Results ===")
print("Stain val:", s_val["accuracy"], s_val["macro_f1"])
print("Stain test:", s_test["accuracy"], s_test["macro_f1"])
print("Region val:", r_val["accuracy"], r_val["macro_f1"], r_val.get("roc_auc"))
print("Region test:", r_test["accuracy"], r_test["macro_f1"], r_test.get("roc_auc"))
print("CD3 F1:", mt_cd3_f1, "(baseline 0.327)")
print("Done. Report saved.")
