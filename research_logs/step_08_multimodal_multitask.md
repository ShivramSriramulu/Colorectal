# Step 8 — Multimodal Multi-Task Model

## Objective
Train image+metadata fusion model for stain and region classification.

## Architecture
- ResNet50 image encoder
- Metadata MLP (33 -> 64 -> 64)
- Fusion block (concat -> 256)
- Stain head (7 classes)
- Region head (2 classes)

## Best run (lambda_stain=1.5, lambda_region=1.0)

### Stain
- Val: acc=0.7973, macro F1=0.7840
- Test: acc=0.7699, macro F1=0.7492

### Region
- Val: acc=0.8018, macro F1=0.8015, ROC-AUC=0.8871844817790764
- Test: acc=0.8142, macro F1=0.8130, ROC-AUC=0.8979479949874686

## Per-class stain F1
    class  precision    recall        f1  support
0      HE   1.000000  1.000000  1.000000       33
1     CD3   0.583333  0.212121  0.311111       33
2     CD8   0.566038  1.000000  0.722892       30
3  CD45RO   0.730769  0.678571  0.703704       28
4     PD1   0.756757  0.823529  0.788732       34
5    LAG3   0.800000  0.823529  0.811594       34
6    TIM3   0.966667  0.852941  0.906250       34

## CD3
- Image single-task: 0.327
- Image multi-task: 0.464
- Fusion multi-task: 0.311
- Fusion vs single-task: no improvement
- Fusion vs multi-task: no improvement

## Ablation (lambda_stain)
| lambda_stain | lambda_region | test stain F1 | test region F1 |
|--------------|---------------|---------------|---------------|
| 1.0 | 1.0 | 0.7276 | 0.8138 |
| 1.5 | 1.0 | 0.7492 | 0.8130 |
Winner: lambda_stain=1.5

## Comparison
| Model | Stain Test F1 | Region Test F1 | Region ROC-AUC |
|-------|---------------|---------------|---------------|
| image_single | 0.757 | 0.840 | 0.911 |
| image_multitask | 0.745 | 0.822 | 0.914 |
| metadata_only | 0.126 | 0.490 | 0.500 |
| fusion_multitask | 0.749 | 0.813 | 0.898 |

## Conclusions
- Fusion vs image-only single-task stain: 0.749 vs 0.757 (no improvement)
- Fusion vs image-only multi-task stain: 0.749 vs 0.745 (improved)
- Fusion vs image-only region: 0.813 vs 0.840 (no improvement)
- CD3: fusion does not improve over multi-task
- Recommendation: Image-only may suffice; fusion adds marginal or no gain
