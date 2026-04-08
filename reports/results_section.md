# Results

## Model comparison
- **Single-task stain:** test macro F1 0.809 ± 0.009 (most stable)
- **Multi-task:** test stain F1 0.781 ± 0.040 (higher variance)
- **Fusion:** test stain F1 0.808 ± 0.026 (competitive, less stable)
- **Metadata-only:** stain F1 0.126, region F1 0.49 (weak)

## CD3 analysis
CD3 is the hardest class. Mean CD3 F1: single-task 0.58 ± 0.04, multi-task 0.52 ± 0.14, fusion 0.56 ± 0.10. Fusion and multi-task can improve CD3 in some runs but not consistently.

## Region classification
Region (CT vs IM) is largely image-driven. Image-only baselines achieve ~0.84 accuracy, 0.91 ROC-AUC. Region repeated-seed results are incomplete for multi-task; fusion has seed 62 only (test region F1 0.854).
