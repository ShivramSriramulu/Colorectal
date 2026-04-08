"""Run Step 9 repeated-seed stability experiment."""
import sys
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

from pathlib import Path
import pandas as pd

ROOT = Path("/Users/shivramsriramulu/Downloads/Colorectal Cancer Immune Cell Markers")
sys.path.insert(0, str(ROOT))

from src.run_experiments import run_repeated_seed_experiment

print("Running repeated-seed experiment (seeds=42,52,62, epochs=20)...")
summary_df, per_class_df, cd3_df, comparison_df = run_repeated_seed_experiment(
    root=ROOT,
    seeds=[42, 52, 62],
    epochs=20,
)
print("\n=== Summary ===")
print(summary_df.to_string())
print("\n=== CD3 F1 by model/seed ===")
print(cd3_df.to_string())
print("\n=== Mean ± Std ===")
pivot = comparison_df.pivot(index="model", columns="metric", values="mean_std_str")
print(pivot.to_string())

# Write research log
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

if fusion_better_stain and fusion_better_cd3 and fusion_stable:
    rec = "Fusion is consistently better and stable — recommend as final model."
elif fusion_better_stain or fusion_better_cd3:
    rec = "Fusion shows occasional gains but variance is high — consider more seeds or image-only."
else:
    rec = "Fusion does not consistently beat image-only — recommend image-only single-task or multi-task."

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
print("\nReport saved to research_logs/step_09_repeated_seed_stability.md")
