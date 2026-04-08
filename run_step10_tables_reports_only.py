"""Step 10: Generate tables and reports only (no matplotlib/figures).
Use when matplotlib/NumPy compatibility prevents full run_step10.py."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs"
REP = ROOT / "reports"
REP.mkdir(exist_ok=True)

from src.report_utils import save_all_tables, build_final_figure_manifest
save_all_tables(ROOT)
build_final_figure_manifest(ROOT).to_csv(OUT / "final_figure_manifest.csv", index=False)

# Reports (same content as run_step10.py)
abstract = """# Abstract

We present a systematic evaluation of image-based and multimodal approaches for stain and region classification in colorectal cancer immune cell marker (CRC-ICM) histopathology images. Using a cohort of 130 patients and 1,152 image patches, we trained single-task and multi-task ResNet50 models, metadata-only baselines, and image+metadata fusion models. Our repeated-seed experiments (3 seeds) show that **image-only single-task stain classification achieves the strongest and most stable performance** (test macro F1 0.809 ± 0.009). Fusion is competitive but not consistently better (0.808 ± 0.026). Metadata-only models perform poorly (stain F1 0.126, region ROC-AUC ~0.50). CD3 remains the hardest stain class. We recommend the image-only single-task stain model as the final choice for deployment.
"""
results = """# Results

## Model comparison
- **Single-task stain:** test macro F1 0.809 ± 0.009 (most stable)
- **Multi-task:** test stain F1 0.781 ± 0.040 (higher variance)
- **Fusion:** test stain F1 0.808 ± 0.026 (competitive, less stable)
- **Metadata-only:** stain F1 0.126, region F1 0.49 (weak)

## CD3 analysis
CD3 is the hardest class. Mean CD3 F1: single-task 0.58 ± 0.04, multi-task 0.52 ± 0.14, fusion 0.56 ± 0.10.

## Region classification
Region repeated-seed results incomplete; fusion seed 62 only (test region F1 0.854).
"""
discussion = """# Discussion

Image-only single-task stain classification is the recommended primary model. Metadata adds little signal. Repeated-seed analysis emphasizes mean ± std.
"""
limitations = """# Limitations

1. Small cohort (130 patients)
2. CD3 confusion with CD8/CD45RO
3. Region repeated-seed incomplete
4. Metadata-only weak
5. CPU-only training
6. Single institution
"""
final_report = f"""# CRC-ICM-v1 Final Report

{abstract}

{results}

{discussion}

{limitations}

## Final model recommendation
**Image-only single-task stain ResNet50** (F1 0.809 ± 0.009).

## Top 3 conclusions
1. Image-only single-task is best for stain classification.
2. Metadata adds little; fusion competitive but less stable.
3. CD3 hardest; fusion can help occasionally with high variance.

## Top 3 limitations
1. Small cohort  2. CD3 confusion  3. Region repeated-seed incomplete.

## Future work
1. Larger multi-center validation.  2. CD3-specific strategies.  3. Full repeated-seed region.
"""
presentation = """# Presentation summary
- Best: Image-only single-task stain (F1 0.809 ± 0.009)
- Fusion: Competitive but less stable
- Metadata: Weak (F1 0.13)
- Recommendation: Deploy single-task stain model
"""
for name, content in [("abstract.md", abstract), ("results_section.md", results), ("discussion_section.md", discussion), ("limitations_section.md", limitations), ("final_report.md", final_report), ("presentation_summary.md", presentation)]:
    (REP / name).write_text(content, encoding="utf-8")

print("Tables and reports saved. Run run_step10.py for figures (requires matplotlib, cv2, umap-learn).")
