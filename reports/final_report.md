# CRC-ICM-v1 Final Report

# Abstract

We present a systematic evaluation of image-based and multimodal approaches for stain and region classification in colorectal cancer immune cell marker (CRC-ICM) histopathology images. Using a cohort of 130 patients and 1,152 image patches, we trained single-task and multi-task ResNet50 models, metadata-only baselines, and image+metadata fusion models. Our repeated-seed experiments (3 seeds) show that image-only single-task stain classification achieves the strongest and most stable performance (test macro F1 0.809 ± 0.009). Fusion is competitive but not consistently better (0.808 ± 0.026). Metadata-only models perform poorly (stain F1 0.126, region ROC-AUC ~0.50), confirming that morphological signal dominates. CD3 remains the hardest stain class, with frequent confusion to CD8 and CD45RO. We recommend the image-only single-task stain model as the final choice for deployment.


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


# Discussion

Our findings support the use of image-only single-task stain classification as the primary model. The addition of metadata or joint training with region does not yield consistent gains; fusion shows occasional improvement on CD3 but at the cost of higher variance. Metadata alone carries little predictive signal for stain or region, consistent with the view that morphology drives these labels. The repeated-seed analysis highlights the importance of reporting mean ± std rather than point estimates.


# Limitations

1. **Small cohort:** 130 patients limits statistical power and increases overfitting risk.
2. **CD3 difficulty:** CD3 is often confused with CD8 and CD45RO; F1 varies widely (0.35–0.67) across seeds.
3. **Incomplete region repeated-seed:** Multi-task and fusion region metrics are from single or partial seeds only.
4. **Metadata-only weak:** Metadata carries minimal standalone signal.
5. **CPU-only training:** Limited epochs; no large hyperparameter search.
6. **Single institution:** Generalizability to other centers unknown.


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
