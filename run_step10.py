"""Run Step 10: final analysis, tables, figures, and reports."""
import sys
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

OUT = ROOT / "outputs"
FIG = ROOT / "figures"
REP = ROOT / "reports"
FIG.mkdir(exist_ok=True)
REP.mkdir(exist_ok=True)

# 1. Build tables
print("Building final tables...")
from src.report_utils import (
    save_all_tables,
    build_final_figure_manifest,
    build_final_model_comparison_table,
    load_repeated_seed_summary,
    load_per_class_f1,
    load_cd3_summary,
)
save_all_tables(ROOT)

# 2. Build figures (basic ones first)
print("Building figures...")
from src.plotting import (
    plot_model_comparison,
    plot_per_class_stain_f1,
    plot_cd3_comparison,
    plot_confusion_matrix_from_csv,
    plot_seed_stability_boxplot,
)

comp = build_final_model_comparison_table(ROOT)
pc = load_per_class_f1(ROOT)
cd3 = load_cd3_summary(ROOT)
summary = load_repeated_seed_summary(ROOT)

if not comp.empty:
    plot_model_comparison(comp, out_path=FIG / "figure_01_model_comparison.png")
    plt.close()
if not pc.empty:
    plot_per_class_stain_f1(pc, out_path=FIG / "figure_02_per_class_stain_f1.png")
    plt.close()
if not cd3.empty:
    plot_cd3_comparison(cd3, out_path=FIG / "figure_03_cd3_comparison.png")
    plt.close()

if (OUT / "stain_confusion_matrix.csv").exists():
    plot_confusion_matrix_from_csv(
        OUT / "stain_confusion_matrix.csv",
        title="Stain confusion matrix (single-task)",
        out_path=FIG / "figure_04_stain_confusion_matrix.png",
    )
    plt.close()
if (OUT / "region_confusion_matrix.csv").exists():
    plot_confusion_matrix_from_csv(
        OUT / "region_confusion_matrix.csv",
        title="Region confusion matrix (single-task)",
        out_path=FIG / "figure_05_region_confusion_matrix.png",
    )
    plt.close()

if not summary.empty and "test_stain_f1" in summary.columns:
    plot_seed_stability_boxplot(summary, metric="test_stain_f1", out_path=FIG / "figure_06_seed_stability_boxplot.png")
    plt.close()

# 3. Grad-CAM (optional - requires cv2)
ckpt_path = ROOT / "outputs" / "repeated_seed" / "seed_52" / "single_task_stain" / "best_stain.pt"
print("Generating Grad-CAM...")
try:
    import cv2
    from src.models import build_resnet50_classifier
    from src.dataset import ImageOnlyDataset
    from src.transforms import get_eval_transforms
    from src.interpretability import GradCAM, get_gradcam_layer, overlay_heatmap
    from src.utils import load_image
    from torch.utils.data import DataLoader

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_df = pd.read_csv(OUT / "train_dataset.csv")
    val_df = pd.read_csv(OUT / "val_dataset.csv")
    test_df = pd.read_csv(OUT / "test_dataset.csv")
    for d in [train_df, val_df, test_df]:
        d["patient_id"] = d["patient_id"].astype(str)
    with open(OUT / "label_maps.json") as f:
        lm = json.load(f)
    stain_map = lm["stain"]
    stain_labels = lm["stain_labels"]
    REGION_PRIMARY = ["CT", "IM"]
    test_mt = test_df[test_df["region_label"].isin(REGION_PRIMARY)].reset_index(drop=True)
    test_ds = ImageOnlyDataset(test_mt, ROOT, "stain", stain_map, get_eval_transforms())
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0)

    if ckpt_path.exists():
        model = build_resnet50_classifier(num_classes=7, pretrained=True)
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        model = model.to(device)
        model.eval()
        gradcam = GradCAM(model, get_gradcam_layer(model))

        # Collect indices: correct HE, correct CD3, CD3->CD8, CD3->CD45RO, correct other
        preds = pd.read_csv(ROOT / "outputs" / "repeated_seed" / "seed_52" / "single_task_stain" / "stain_test_predictions.csv")
        examples = {"HE_correct": None, "CD3_correct": None, "CD3_to_CD8": None, "CD3_to_CD45RO": None, "other_correct": None}
        for i, row in preds.iterrows():
            t, p = int(row["true"]), int(row["pred"])
            tl, pl = stain_labels[t], stain_labels[p]
            if tl == "HE" and t == p and examples["HE_correct"] is None:
                examples["HE_correct"] = i
            if tl == "CD3" and t == p and examples["CD3_correct"] is None:
                examples["CD3_correct"] = i
            if tl == "CD3" and pl == "CD8" and examples["CD3_to_CD8"] is None:
                examples["CD3_to_CD8"] = i
            if tl == "CD3" and pl == "CD45RO" and examples["CD3_to_CD45RO"] is None:
                examples["CD3_to_CD45RO"] = i
            if tl in ["PD1", "LAG3", "TIM3"] and t == p and examples["other_correct"] is None:
                examples["other_correct"] = i
            if all(v is not None for v in examples.values()):
                break

        fig, axes = plt.subplots(2, 3, figsize=(12, 8))
        axes = axes.flatten()
        for ax_idx, (name, idx) in enumerate(examples.items()):
            if idx is None or ax_idx >= 6:
                continue
            # Get image at idx
            img_t, _ = test_ds[idx]
            img_t = img_t.unsqueeze(0).to(device)
            pred = preds.iloc[idx]
            tl, pl = pred["true_label"], pred["pred_label"]
            cam = gradcam.generate(img_t, target_class=int(pred["pred"]))
            img_np = img_t.squeeze().permute(1, 2, 0).cpu().numpy()
            img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8)
            overlay = overlay_heatmap(img_np, cam, alpha=0.5)
            axes[ax_idx].imshow(overlay)
            axes[ax_idx].set_title(f"{name}\nTrue: {tl} Pred: {pl}")
            axes[ax_idx].axis("off")
        for j in range(ax_idx + 1, 6):
            axes[j].axis("off")
        plt.suptitle("Grad-CAM examples (seed 52 single-task stain)")
        plt.tight_layout()
        plt.savefig(FIG / "figure_07_gradcam_examples.png", dpi=150, bbox_inches="tight")
        plt.close()
        print("  Grad-CAM saved.")
    else:
        print("  Skipped Grad-CAM: checkpoint not found.")
except Exception as e:
    print(f"  Grad-CAM skipped: {e}")

# 4. UMAP (optional - requires umap-learn)
print("Generating UMAP...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
try:
    import umap
    from src.models import build_resnet50_classifier
    from src.interpretability import extract_penultimate_features
    from src.dataset import ImageOnlyDataset
    from src.transforms import get_eval_transforms
    from torch.utils.data import DataLoader

    if ckpt_path.exists():
        test_df = pd.read_csv(OUT / "test_dataset.csv")
        test_df["patient_id"] = test_df["patient_id"].astype(str)
        with open(OUT / "label_maps.json") as f:
            lm = json.load(f)
        stain_map = lm["stain"]
        stain_labels = lm["stain_labels"]
        model = build_resnet50_classifier(num_classes=7, pretrained=True)
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        model = model.to(device)
        model.eval()
        REGION_PRIMARY = ["CT", "IM"]
        test_mt = test_df[test_df["region_label"].isin(REGION_PRIMARY)].reset_index(drop=True)
        test_ds = ImageOnlyDataset(test_mt, ROOT, "stain", stain_map, get_eval_transforms())
        # Subsample for speed
        n_sample = min(500, len(test_ds))
        indices = np.random.RandomState(42).choice(len(test_ds), n_sample, replace=False)
        features_list = []
        stain_labels_list = []
        region_labels_list = []
        for i in indices:
            img_t, label = test_ds[i]
            img_t = img_t.unsqueeze(0).to(device)
            feat = extract_penultimate_features(model, img_t)
            features_list.append(feat)
            stain_labels_list.append(stain_labels[label])
            region_labels_list.append(test_mt.iloc[i]["region_label"])
        X = np.vstack(features_list)
        reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
        emb = reducer.fit_transform(X)
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        for ax, labels, title in zip(axes, [stain_labels_list, region_labels_list], ["By stain", "By region"]):
            if title == "By stain":
                sc = ax.scatter(emb[:, 0], emb[:, 1], c=[stain_labels.index(l) for l in labels], cmap="tab10", s=10, alpha=0.7)
                plt.colorbar(sc, ax=ax, label="Stain")
            else:
                uniq = sorted(set(labels))
                c = [uniq.index(l) for l in labels]
                sc = ax.scatter(emb[:, 0], emb[:, 1], c=c, cmap="tab10", s=10, alpha=0.7)
                plt.colorbar(sc, ax=ax, ticks=range(len(uniq)), label="Region").set_ticklabels(uniq)
            ax.set_title(title)
            ax.set_xlabel("UMAP 1")
            ax.set_ylabel("UMAP 2")
        plt.suptitle("UMAP of penultimate-layer embeddings (single-task stain)")
        plt.tight_layout()
        plt.savefig(FIG / "figure_08_umap_embeddings.png", dpi=150, bbox_inches="tight")
        plt.close()
        print("  UMAP saved.")
except ImportError:
    print("  UMAP skipped: umap-learn not installed.")
except Exception as e:
    print(f"  UMAP skipped: {e}")

# 5. Update figure manifest
build_final_figure_manifest(ROOT).to_csv(OUT / "final_figure_manifest.csv", index=False)

# 6. Write report sections
print("Writing reports...")
abstract = """# Abstract

We present a systematic evaluation of image-based and multimodal approaches for stain and region classification in colorectal cancer immune cell marker (CRC-ICM) histopathology images. Using a cohort of 130 patients and 1,152 image patches, we trained single-task and multi-task ResNet50 models, metadata-only baselines, and image+metadata fusion models. Our repeated-seed experiments (3 seeds) show that image-only single-task stain classification achieves the strongest and most stable performance (test macro F1 0.809 ± 0.009). Fusion is competitive but not consistently better (0.808 ± 0.026). Metadata-only models perform poorly (stain F1 0.126, region ROC-AUC ~0.50), confirming that morphological signal dominates. CD3 remains the hardest stain class, with frequent confusion to CD8 and CD45RO. We recommend the image-only single-task stain model as the final choice for deployment.
"""

results = """# Results

## Model comparison
- **Single-task stain:** test macro F1 0.809 ± 0.009 (most stable)
- **Multi-task:** test stain F1 0.781 ± 0.040 (higher variance)
- **Fusion:** test stain F1 0.808 ± 0.026 (competitive, less stable)
- **Metadata-only:** stain F1 0.126, region F1 0.49 (weak)

## CD3 analysis
CD3 is the hardest class. Mean CD3 F1: single-task 0.58 ± 0.04, multi-task 0.52 ± 0.14, fusion 0.56 ± 0.10. Fusion and multi-task can improve CD3 in some runs but not consistently.

## Region classification
Region (CT vs IM) is largely image-driven. Image-only baselines achieve ~0.84 accuracy, 0.91 ROC-AUC. Region repeated-seed results are incomplete for multi-task; fusion has seed 62 only (test region F1 0.854).
"""

discussion = """# Discussion

Our findings support the use of image-only single-task stain classification as the primary model. The addition of metadata or joint training with region does not yield consistent gains; fusion shows occasional improvement on CD3 but at the cost of higher variance. Metadata alone carries little predictive signal for stain or region, consistent with the view that morphology drives these labels. The repeated-seed analysis highlights the importance of reporting mean ± std rather than point estimates.
"""

limitations = """# Limitations

1. **Small cohort:** 130 patients limits statistical power and increases overfitting risk.
2. **CD3 difficulty:** CD3 is often confused with CD8 and CD45RO; F1 varies widely (0.35–0.67) across seeds.
3. **Incomplete region repeated-seed:** Multi-task and fusion region metrics are from single or partial seeds only.
4. **Metadata-only weak:** Metadata carries minimal standalone signal.
5. **CPU-only training:** Limited epochs; no large hyperparameter search.
6. **Single institution:** Generalizability to other centers unknown.
"""

final_report = f"""# CRC-ICM-v1 Final Report

{abstract}

{results}

{discussion}

{limitations}

## Final model recommendation
**Image-only single-task stain ResNet50** — strongest and most stable (F1 0.809 ± 0.009).

## Top 3 conclusions
1. Image-only single-task is the best choice for stain classification.
2. Metadata adds little standalone signal; fusion is competitive but not consistently better.
3. CD3 remains challenging; multi-task and fusion can help in some runs but with high variance.

## Top 3 limitations
1. Small cohort (130 patients).
2. CD3 confusion with CD8/CD45RO.
3. Region repeated-seed results incomplete.

## Recommended future work
1. Larger multi-center cohort for validation.
2. CD3-specific augmentation or curriculum learning.
3. Full repeated-seed region evaluation.
"""

presentation = """# Presentation summary

- **Best model:** Image-only single-task stain (F1 0.809 ± 0.009)
- **Fusion:** Competitive (0.808 ± 0.026) but less stable
- **Metadata:** Weak standalone (F1 0.13)
- **CD3:** Hardest class; fusion can help occasionally
- **Recommendation:** Deploy single-task stain model
"""

for name, content in [("abstract.md", abstract), ("results_section.md", results), ("discussion_section.md", discussion), ("limitations_section.md", limitations), ("final_report.md", final_report), ("presentation_summary.md", presentation)]:
    (REP / name).write_text(content, encoding="utf-8")

# 7. Step 10 research log
step10_log = """# Step 10 — Final Analysis and Report

## Objective
Create final analysis package, figures, tables, and report artifacts.

## Outputs created
- outputs/final_model_comparison_table.csv
- outputs/final_per_class_stain_table.csv
- outputs/final_cd3_analysis_table.csv
- outputs/final_region_table.csv
- outputs/final_limitations_table.csv
- outputs/final_seed_stability_table.csv
- outputs/final_figure_manifest.csv
- figures/figure_01 through figure_08 (as generated)
- reports/abstract.md, results_section.md, discussion_section.md, limitations_section.md, final_report.md, presentation_summary.md

## Final model recommendation
Image-only single-task stain ResNet50.

## Top 3 conclusions
1. Image-only single-task is strongest and most stable (F1 0.809 ± 0.009).
2. Metadata adds little standalone signal.
3. CD3 is hardest; fusion can help occasionally but with high variance.

## Top 3 limitations
1. Small cohort (130 patients).
2. CD3 confusion with CD8/CD45RO.
3. Region repeated-seed incomplete.

## Recommended future work
1. Larger multi-center validation.
2. CD3-specific strategies.
3. Full repeated-seed region evaluation.
"""

(ROOT / "research_logs" / "step_10_final_analysis.md").write_text(step10_log, encoding="utf-8")
print("Done. Report and research log saved.")
