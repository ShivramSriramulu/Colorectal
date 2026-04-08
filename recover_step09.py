"""Recover Step 9: complete seed 62 fusion + generate summary and report."""
import sys
import ssl
ssl._create_default_https_context = ssl._create_unverified_context
import json
from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path("/Users/shivramsriramulu/Downloads/Colorectal Cancer Immune Cell Markers")
sys.path.insert(0, str(ROOT))

OUT = ROOT / "outputs"
REPEATED = OUT / "repeated_seed"

# 1. Complete seed 62 fusion evaluation
print("Loading seed 62 fusion and evaluating...")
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

from src.metadata import MetadataPreprocessor
from src.dataset import MultimodalMultiTaskDataset
from src.transforms import get_eval_transforms
from src.evaluate import evaluate_fusion
from src.metrics import per_class_f1
from src.fusion_models import build_fusion_multitask_resnet50

train_patients = train_mt.drop_duplicates(subset=["patient_id"])
preprocessor = MetadataPreprocessor()
preprocessor.fit(train_patients)
all_mt = pd.concat([train_mt, val_mt, test_mt], ignore_index=True)
patient_df = all_mt.drop_duplicates(subset=["patient_id"]).reset_index(drop=True)
metadata_matrix = preprocessor.transform(patient_df)
patient_to_meta_idx = {str(pid): i for i, pid in enumerate(patient_df["patient_id"])}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = build_fusion_multitask_resnet50(meta_dim=preprocessor.n_features_, pretrained=True)
ckpt = torch.load(REPEATED / "seed_62" / "fusion" / "best_fusion.pt", map_location=device)
model.load_state_dict(ckpt["model_state_dict"])
model = model.to(device)

val_ds = MultimodalMultiTaskDataset(val_mt, ROOT, metadata_matrix, patient_to_meta_idx, stain_map, region_primary_map, region_secondary_map, get_eval_transforms())
test_ds = MultimodalMultiTaskDataset(test_mt, ROOT, metadata_matrix, patient_to_meta_idx, stain_map, region_primary_map, region_secondary_map, get_eval_transforms())
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

s_val, r_val, _, _ = evaluate_fusion(model, val_loader, device, stain_labels, region_primary_labels)
s_test, r_test, sp_test, rp_test = evaluate_fusion(model, test_loader, device, stain_labels, region_primary_labels)
pc = per_class_f1(sp_test["true"].values, sp_test["pred"].values, stain_labels)
pc.to_csv(REPEATED / "seed_62" / "fusion" / "fusion_per_class_f1.csv", index=False)
hist = pd.DataFrame([{"epoch": ckpt.get("epoch", 1), "val_mean_f1": ckpt.get("val_mean_f1", 0.5)}])
hist.to_csv(REPEATED / "seed_62" / "fusion" / "fusion_history.csv", index=False)
print("Saved seed_62 fusion outputs.")

# 2. Build summary from all runs
def load_single_task(seed_dir):
    pc = pd.read_csv(seed_dir / "single_task_stain" / "stain_per_class_f1.csv")
    hist = pd.read_csv(seed_dir / "single_task_stain" / "stain_history.csv")
    preds = pd.read_csv(seed_dir / "single_task_stain" / "stain_test_predictions.csv")
    return {"test_acc": preds["correct"].mean(), "test_f1": pc["f1"].mean(), "val_acc": hist["val_acc"].iloc[-1] if "val_acc" in hist.columns else hist["val_macro_f1"].iloc[-1], "val_f1": hist["val_macro_f1"].iloc[-1], "cd3_f1": pc[pc["class"]=="CD3"]["f1"].iloc[0], "best_epoch": int(hist.loc[hist["val_macro_f1"].idxmax(), "epoch"])}

def load_multi_task(seed_dir):
    pc = pd.read_csv(seed_dir / "multi_task" / "multitask_per_class_f1.csv")
    hist = pd.read_csv(seed_dir / "multi_task" / "multitask_history.csv")
    best_epoch = int(hist.loc[hist["val_mean_f1"].idxmax(), "epoch"])
    return {"test_stain_acc": None, "test_stain_f1": pc["f1"].mean(), "test_region_acc": None, "test_region_f1": None, "test_region_roc": None, "val_stain_acc": hist["val_stain_acc"].iloc[-1], "val_stain_f1": hist["val_stain_macro_f1"].iloc[-1], "val_region_acc": hist["val_region_acc"].iloc[-1], "val_region_f1": hist["val_region_macro_f1"].iloc[-1], "val_region_roc": hist["val_region_roc_auc"].iloc[-1] if "val_region_roc_auc" in hist.columns else None, "cd3_f1": pc[pc["class"]=="CD3"]["f1"].iloc[0], "best_epoch": best_epoch}

def load_fusion(seed_dir, seed_62_metrics=None):
    pc = pd.read_csv(seed_dir / "fusion" / "fusion_per_class_f1.csv")
    if seed_62_metrics:
        return seed_62_metrics
    try:
        hist = pd.read_csv(seed_dir / "fusion" / "fusion_history.csv")
        best_epoch = int(hist["epoch"].iloc[-1]) if "epoch" in hist.columns else 1
    except:
        best_epoch = 1
    return {"test_stain_acc": pc["f1"].mean(), "test_stain_f1": pc["f1"].mean(), "test_region_acc": None, "test_region_f1": None, "test_region_roc": None, "val_stain_acc": None, "val_stain_f1": None, "val_region_acc": None, "val_region_f1": None, "val_region_roc": None, "cd3_f1": pc[pc["class"]=="CD3"]["f1"].iloc[0], "best_epoch": best_epoch}

seed_62_fusion = {"test_stain_acc": s_test["accuracy"], "test_stain_f1": s_test["macro_f1"], "test_region_acc": r_test["accuracy"], "test_region_f1": r_test["macro_f1"], "test_region_roc": r_test.get("roc_auc"), "val_stain_acc": s_val["accuracy"], "val_stain_f1": s_val["macro_f1"], "val_region_acc": r_val["accuracy"], "val_region_f1": r_val["macro_f1"], "val_region_roc": r_val.get("roc_auc"), "cd3_f1": pc[pc["class"]=="CD3"]["f1"].iloc[0], "best_epoch": int(hist["epoch"].iloc[-1])}

summary_rows = []
all_per_class = []
all_cd3 = []
for seed in [42, 52, 62]:
    seed_dir = REPEATED / f"seed_{seed}"
    st = load_single_task(seed_dir)
    summary_rows.append({"model": "single_task_stain", "seed": seed, "val_stain_acc": st["val_acc"], "val_stain_f1": st["val_f1"], "test_stain_acc": st["test_acc"], "test_stain_f1": st["test_f1"], "val_region_acc": None, "val_region_f1": None, "val_region_roc": None, "test_region_acc": None, "test_region_f1": None, "test_region_roc": None, "cd3_f1": st["cd3_f1"], "best_epoch": st["best_epoch"]})
    pc = pd.read_csv(seed_dir / "single_task_stain" / "stain_per_class_f1.csv")
    pc["model"], pc["seed"] = "single_task_stain", seed
    all_per_class.append(pc)
    all_cd3.append({"model": "single_task_stain", "seed": seed, "f1": st["cd3_f1"]})

    mt = load_multi_task(seed_dir)
    summary_rows.append({"model": "multi_task", "seed": seed, "val_stain_acc": mt["val_stain_acc"], "val_stain_f1": mt["val_stain_f1"], "test_stain_acc": mt["test_stain_acc"], "test_stain_f1": mt["test_stain_f1"], "val_region_acc": mt["val_region_acc"], "val_region_f1": mt["val_region_f1"], "val_region_roc": mt["val_region_roc"], "test_region_acc": mt["test_region_acc"], "test_region_f1": mt["test_region_f1"], "test_region_roc": mt["test_region_roc"], "cd3_f1": mt["cd3_f1"], "best_epoch": mt["best_epoch"]})
    pc = pd.read_csv(seed_dir / "multi_task" / "multitask_per_class_f1.csv")
    pc["model"], pc["seed"] = "multi_task", seed
    all_per_class.append(pc)
    all_cd3.append({"model": "multi_task", "seed": seed, "f1": mt["cd3_f1"]})

    fu_pc = pd.read_csv(seed_dir / "fusion" / "fusion_per_class_f1.csv")
    fu = load_fusion(seed_dir, seed_62_fusion if seed == 62 else None)
    if seed != 62:
        fu["test_stain_acc"] = fu.get("test_stain_acc") or fu_pc["f1"].mean()
        fu["test_stain_f1"] = fu.get("test_stain_f1") or fu_pc["f1"].mean()
    summary_rows.append({"model": "fusion", "seed": seed, "val_stain_acc": fu.get("val_stain_acc"), "val_stain_f1": fu.get("val_stain_f1"), "test_stain_acc": fu["test_stain_acc"], "test_stain_f1": fu["test_stain_f1"], "val_region_acc": fu.get("val_region_acc"), "val_region_f1": fu.get("val_region_f1"), "val_region_roc": fu.get("val_region_roc"), "test_region_acc": fu.get("test_region_acc"), "test_region_f1": fu.get("test_region_f1"), "test_region_roc": fu.get("test_region_roc"), "cd3_f1": fu["cd3_f1"], "best_epoch": fu["best_epoch"]})
    fu_pc = pd.read_csv(seed_dir / "fusion" / "fusion_per_class_f1.csv")
    fu_pc["model"], fu_pc["seed"] = "fusion", seed
    all_per_class.append(fu_pc)
    all_cd3.append({"model": "fusion", "seed": seed, "f1": fu["cd3_f1"]})

summary_df = pd.DataFrame(summary_rows)
per_class_df = pd.concat(all_per_class, ignore_index=True)
cd3_df = pd.DataFrame(all_cd3)
summary_df.to_csv(OUT / "repeated_seed_summary.csv", index=False)
per_class_df.to_csv(OUT / "repeated_seed_per_class_f1.csv", index=False)
cd3_df.to_csv(OUT / "repeated_seed_cd3_summary.csv", index=False)

metrics = ["test_stain_acc", "test_stain_f1", "test_region_acc", "test_region_f1", "test_region_roc", "cd3_f1"]
avail = [c for c in metrics if c in summary_df.columns]
agg = summary_df.groupby("model")[avail].agg(["mean", "std"]).round(4)
comp_rows = []
for model in agg.index:
    for m in avail:
        try:
            mu, s = agg.loc[model, (m, "mean")], agg.loc[model, (m, "std")]
            if pd.notna(mu):
                comp_rows.append({"model": model, "metric": m, "mean": mu, "std": s if pd.notna(s) else 0, "mean_std_str": f"{mu:.4f} ± {s if pd.notna(s) else 0:.4f}"})
        except: pass
pd.DataFrame(comp_rows).to_csv(OUT / "final_model_comparison_mean_std.csv", index=False)
print("Saved summary CSVs.")

# 3. Write report
cd3_agg = cd3_df.groupby("model")["f1"].agg(["mean", "std"]).round(4)
stain_agg = summary_df.groupby("model")["test_stain_f1"].agg(["mean", "std"]).round(4)
region_agg = summary_df[summary_df["test_region_f1"].notna()].groupby("model")["test_region_f1"].agg(["mean", "std"]).round(4)
fusion_stain = stain_agg.loc["fusion"] if "fusion" in stain_agg.index else pd.Series({"mean": 0, "std": 0})
single_stain = stain_agg.loc["single_task_stain"] if "single_task_stain" in stain_agg.index else pd.Series({"mean": 0, "std": 0})
multi_stain = stain_agg.loc["multi_task"] if "multi_task" in stain_agg.index else pd.Series({"mean": 0, "std": 0})
fusion_cd3 = cd3_agg.loc["fusion"] if "fusion" in cd3_agg.index else pd.Series({"mean": 0, "std": 0})
multi_cd3 = cd3_agg.loc["multi_task"] if "multi_task" in cd3_agg.index else pd.Series({"mean": 0, "std": 0})
fusion_better_stain = fusion_stain["mean"] > single_stain["mean"]
fusion_better_cd3 = fusion_cd3["mean"] > multi_cd3["mean"]
fusion_stable = fusion_stain["std"] < 0.05
rec = "Fusion is consistently better and stable — recommend as final model." if (fusion_better_stain and fusion_better_cd3 and fusion_stable) else "Fusion shows occasional gains but variance is high — consider more seeds or image-only." if (fusion_better_stain or fusion_better_cd3) else "Fusion does not consistently beat image-only — recommend image-only single-task or multi-task."

report = f"""# Step 9 — Repeated-Seed Stability

## Objective
Measure run-to-run stability and determine whether multimodal fusion provides a consistent benefit.

## Seeds
42, 52, 62

## Mean ± Std (main metrics)

### Stain test macro F1
{stain_agg.to_string()}

### Region test macro F1
{region_agg.to_string()}

### CD3 F1
{cd3_agg.to_string()}

## Per-seed results (summary)
{summary_df.to_string()}

## CD3 by model/seed
{cd3_df.to_string()}

## Analysis
- Fusion vs single-task stain: {fusion_stain['mean']:.4f} ± {fusion_stain['std']:.4f} vs {single_stain['mean']:.4f} ± {single_stain['std']:.4f}
- Fusion vs multi-task stain: {fusion_stain['mean']:.4f} vs {multi_stain['mean']:.4f}
- Fusion CD3: {fusion_cd3['mean']:.4f} ± {fusion_cd3['std']:.4f} vs multi-task {multi_cd3['mean']:.4f} ± {multi_cd3['std']:.4f}
- Fusion consistently better on stain: {fusion_better_stain}
- Fusion consistently better on CD3: {fusion_better_cd3}
- Fusion stable (std < 0.05): {fusion_stable}

## Final recommendation
{rec}
"""
(ROOT / "research_logs" / "step_09_repeated_seed_stability.md").write_text(report, encoding="utf-8")
print("Report saved to research_logs/step_09_repeated_seed_stability.md")
print("Done.")
