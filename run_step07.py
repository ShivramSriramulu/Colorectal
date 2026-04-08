"""Run Step 7 metadata-only baselines and collect outputs."""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/shivramsriramulu/Downloads/Colorectal Cancer Immune Cell Markers")
sys.path.insert(0, str(ROOT))

from src.metadata import MetadataPreprocessor
from src.train_tabular import train_tabular_stain, train_tabular_region, get_feature_importance
from src.metrics import per_class_f1

OUT = ROOT / "outputs"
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

# Fit preprocessor on train only
train_patients = train_df.drop_duplicates(subset=["patient_id"])
preprocessor = MetadataPreprocessor()
preprocessor.fit(train_patients)
feature_names = preprocessor.feature_names_out_

X_train = preprocessor.transform(train_df)
X_val = preprocessor.transform(val_df)
X_test = preprocessor.transform(test_df)

y_stain_train = np.array([stain_map[s] for s in train_df["stain_label"]])
y_stain_val = np.array([stain_map[s] for s in val_df["stain_label"]])
y_stain_test = np.array([stain_map[s] for s in test_df["stain_label"]])

REGION_PRIMARY = ["CT", "IM"]
train_region = train_df[train_df["region_label"].isin(REGION_PRIMARY)]
val_region = val_df[val_df["region_label"].isin(REGION_PRIMARY)]
test_region = test_df[test_df["region_label"].isin(REGION_PRIMARY)]

X_train_region = preprocessor.transform(train_region)
X_val_region = preprocessor.transform(val_region)
X_test_region = preprocessor.transform(test_region)
y_region_train = np.array([region_primary_map[r] for r in train_region["region_label"]])
y_region_val = np.array([region_primary_map[r] for r in val_region["region_label"]])
y_region_test = np.array([region_primary_map[r] for r in test_region["region_label"]])

print("Training stain baselines...")
results_stain = {}
for name, mtype in [("logistic", "logistic"), ("rf", "rf")]:
    model, metrics, vp, tp = train_tabular_stain(
        X_train, y_stain_train, X_val, y_stain_val, X_test, y_stain_test,
        stain_labels, model_type=mtype,
    )
    results_stain[name] = {"model": model, "metrics": metrics, "val_preds": vp, "test_preds": tp}
    print(f"  {name}: test acc={metrics['test']['accuracy']:.4f} F1={metrics['test']['macro_f1']:.4f}")

print("Training region baselines...")
results_region = {}
for name, mtype in [("logistic", "logistic"), ("rf", "rf")]:
    model, metrics, vp, tp = train_tabular_region(
        X_train_region, y_region_train, X_val_region, y_region_val, X_test_region, y_region_test,
        region_primary_labels, model_type=mtype,
    )
    results_region[name] = {"model": model, "metrics": metrics, "val_preds": vp, "test_preds": tp}
    roc = metrics["test"].get("roc_auc", "N/A")
    print(f"  {name}: test acc={metrics['test']['accuracy']:.4f} F1={metrics['test']['macro_f1']:.4f} ROC-AUC={roc}")

best_stain = "rf" if results_stain["rf"]["metrics"]["test"]["macro_f1"] >= results_stain["logistic"]["metrics"]["test"]["macro_f1"] else "logistic"
best_region = "rf" if results_region["rf"]["metrics"]["test"]["macro_f1"] >= results_region["logistic"]["metrics"]["test"]["macro_f1"] else "logistic"

# Save outputs
stain_res = []
for name, r in results_stain.items():
    for split in ["val", "test"]:
        m = r["metrics"][split]
        stain_res.append({"model": name, "split": split, "accuracy": m["accuracy"], "macro_precision": m["macro_precision"], "macro_recall": m["macro_recall"], "macro_f1": m["macro_f1"]})
pd.DataFrame(stain_res).to_csv(OUT / "metadata_stain_results.csv", index=False)

region_res = []
for name, r in results_region.items():
    for split in ["val", "test"]:
        m = r["metrics"][split]
        region_res.append({"model": name, "split": split, "accuracy": m["accuracy"], "macro_precision": m["macro_precision"], "macro_recall": m["macro_recall"], "macro_f1": m["macro_f1"], "roc_auc": m.get("roc_auc")})
pd.DataFrame(region_res).to_csv(OUT / "metadata_region_results.csv", index=False)

results_stain[best_stain]["val_preds"].to_csv(OUT / "metadata_stain_val_predictions.csv", index=False)
results_stain[best_stain]["test_preds"].to_csv(OUT / "metadata_stain_test_predictions.csv", index=False)
results_region[best_region]["val_preds"].to_csv(OUT / "metadata_region_val_predictions.csv", index=False)
results_region[best_region]["test_preds"].to_csv(OUT / "metadata_region_test_predictions.csv", index=False)

fi_stain = get_feature_importance(results_stain["rf"]["model"], feature_names, "rf")
fi_region = get_feature_importance(results_region["rf"]["model"], feature_names, "rf")
fi_combined = fi_stain.rename(columns={"importance": "stain_importance"}).merge(
    fi_region[["feature", "importance"]].rename(columns={"importance": "region_importance"}),
    on="feature", how="outer"
).fillna(0)
fi_combined["mean_importance"] = (fi_combined["stain_importance"] + fi_combined["region_importance"]) / 2
fi_combined.to_csv(OUT / "metadata_feature_importance.csv", index=False)

# Comparison table
image_stain_test = {"accuracy": 0.761, "macro_f1": 0.757}
image_region_test = {"accuracy": 0.841, "macro_f1": 0.840, "roc_auc": 0.911}
mt_stain_test = {"accuracy": 0.752, "macro_f1": 0.745}
mt_region_test = {"accuracy": 0.823, "macro_f1": 0.822, "roc_auc": 0.914}
meta_stain = results_stain[best_stain]["metrics"]
meta_region = results_region[best_region]["metrics"]

comparison = pd.DataFrame([
    {"task": "stain", "split": "test", "model": "image_single", "accuracy": image_stain_test["accuracy"], "macro_f1": image_stain_test["macro_f1"], "roc_auc": None},
    {"task": "stain", "split": "test", "model": "image_multitask", "accuracy": mt_stain_test["accuracy"], "macro_f1": mt_stain_test["macro_f1"], "roc_auc": None},
    {"task": "stain", "split": "test", "model": "metadata_only", "accuracy": meta_stain["test"]["accuracy"], "macro_f1": meta_stain["test"]["macro_f1"], "roc_auc": None},
    {"task": "region", "split": "test", "model": "image_single", "accuracy": image_region_test["accuracy"], "macro_f1": image_region_test["macro_f1"], "roc_auc": image_region_test["roc_auc"]},
    {"task": "region", "split": "test", "model": "image_multitask", "accuracy": mt_region_test["accuracy"], "macro_f1": mt_region_test["macro_f1"], "roc_auc": mt_region_test["roc_auc"]},
    {"task": "region", "split": "test", "model": "metadata_only", "accuracy": meta_region["test"]["accuracy"], "macro_f1": meta_region["test"]["macro_f1"], "roc_auc": meta_region["test"].get("roc_auc")},
])
comparison.to_csv(OUT / "metadata_comparison_table.csv", index=False)

# Report
per_class = per_class_f1(
    results_stain[best_stain]["test_preds"]["true"].values,
    results_stain[best_stain]["test_preds"]["pred"].values,
    stain_labels,
)
top_features = fi_combined.nlargest(10, "mean_importance")[["feature", "stain_importance", "region_importance"]].to_string()

report = f"""# Step 7 — Metadata-Only Baselines

## Best metadata-only stain metrics ({best_stain})
- Val: acc={meta_stain["val"]["accuracy"]:.4f}, macro F1={meta_stain["val"]["macro_f1"]:.4f}
- Test: acc={meta_stain["test"]["accuracy"]:.4f}, macro F1={meta_stain["test"]["macro_f1"]:.4f}

## Best metadata-only region metrics ({best_region})
- Val: acc={meta_region["val"]["accuracy"]:.4f}, macro F1={meta_region["val"]["macro_f1"]:.4f}, ROC-AUC={meta_region["val"].get("roc_auc", "N/A")}
- Test: acc={meta_region["test"]["accuracy"]:.4f}, macro F1={meta_region["test"]["macro_f1"]:.4f}, ROC-AUC={meta_region["test"].get("roc_auc", "N/A")}

## Per-class stain F1 (metadata-only)
{per_class.to_string()}

## Top metadata features (RF)
{top_features}

## Comparison vs image-only
| Task | Model | Test Acc | Test F1 | ROC-AUC |
|------|-------|----------|---------|---------|
| Stain | image_single | {image_stain_test["accuracy"]:.3f} | {image_stain_test["macro_f1"]:.3f} | - |
| Stain | image_multitask | {mt_stain_test["accuracy"]:.3f} | {mt_stain_test["macro_f1"]:.3f} | - |
| Stain | metadata_only | {meta_stain["test"]["accuracy"]:.3f} | {meta_stain["test"]["macro_f1"]:.3f} | - |
| Region | image_single | {image_region_test["accuracy"]:.3f} | {image_region_test["macro_f1"]:.3f} | {image_region_test["roc_auc"]:.3f} |
| Region | image_multitask | {mt_region_test["accuracy"]:.3f} | {mt_region_test["macro_f1"]:.3f} | {mt_region_test["roc_auc"]:.3f} |
| Region | metadata_only | {meta_region["test"]["accuracy"]:.3f} | {meta_region["test"]["macro_f1"]:.3f} | {meta_region["test"].get("roc_auc") or 0:.3f} |

## Conclusions
- Metadata-only stain: {"clearly weaker" if meta_stain["test"]["macro_f1"] < 0.5 else "moderately competitive"} than image-only ({meta_stain["test"]["macro_f1"]:.3f} vs {image_stain_test["macro_f1"]:.3f})
- Metadata-only region: {"clearly weaker" if meta_region["test"]["macro_f1"] < 0.6 else "moderately competitive"} than image-only ({meta_region["test"]["macro_f1"]:.3f} vs {image_region_test["macro_f1"]:.3f})
- Multimodal fusion: {"likely worthwhile" if meta_stain["test"]["macro_f1"] < image_stain_test["macro_f1"] or meta_region["test"]["macro_f1"] < image_region_test["macro_f1"] else "to be evaluated"} — metadata may provide complementary context.
"""

(ROOT / "research_logs" / "step_07_metadata_only.md").write_text(report, encoding="utf-8")

print("\n=== Step 7 Results ===")
print(f"Best stain ({best_stain}): test acc={meta_stain['test']['accuracy']:.4f} F1={meta_stain['test']['macro_f1']:.4f}")
print(f"Best region ({best_region}): test acc={meta_region['test']['accuracy']:.4f} F1={meta_region['test']['macro_f1']:.4f} ROC-AUC={meta_region['test'].get('roc_auc')}")
print("Top features:", list(fi_combined.nlargest(5, "mean_importance")["feature"].values))
print("Done. Report saved.")
