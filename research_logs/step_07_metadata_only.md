# Step 7 — Metadata-Only Baselines

## Best metadata-only stain metrics (logistic)
- Val: acc=0.1352, macro F1=0.1029
- Test: acc=0.1434, macro F1=0.1256

## Best metadata-only region metrics (logistic)
- Val: acc=0.5000, macro F1=0.4995, ROC-AUC=0.5
- Test: acc=0.4912, macro F1=0.4903, ROC-AUC=0.4995300751879699

## Per-class stain F1 (metadata-only)
    class  precision    recall        f1  support
0      HE   0.121212  0.242424  0.161616       33
1     CD3   0.171875  0.261905  0.207547       42
2     CD8   0.000000  0.000000  0.000000       38
3  CD45RO   0.125000  0.194444  0.152174       36
4     PD1   0.210526  0.117647  0.150943       34
5    LAG3   0.102564  0.117647  0.109589       34
6    TIM3   0.285714  0.058824  0.097561       34

## Top metadata features (RF)
                                     feature  stain_importance  region_importance
0                                        Age          0.149000           0.168334
29                           Tumor Size (cm)          0.131022           0.134626
18                          Total TILs Tumor          0.125575           0.124394
19             Tumor Budding__Posetive (Low)          0.039296           0.038258
2   Histological Grade __Well differentiated          0.038283           0.036691
3      LVI\nLymphovascular Invasion__Present          0.035732           0.036289
26                   Tumor Location__Sigmoid          0.036642           0.034740
9                                  Sex__Male          0.040005           0.030241
30       Tumor Type__Mucinous Adenocarcinoma          0.030043           0.032534
13                             TLS__Posetive          0.033618           0.028873

## Comparison vs image-only
| Task | Model | Test Acc | Test F1 | ROC-AUC |
|------|-------|----------|---------|---------|
| Stain | image_single | 0.761 | 0.757 | - |
| Stain | image_multitask | 0.752 | 0.745 | - |
| Stain | metadata_only | 0.143 | 0.126 | - |
| Region | image_single | 0.841 | 0.840 | 0.911 |
| Region | image_multitask | 0.823 | 0.822 | 0.914 |
| Region | metadata_only | 0.491 | 0.490 | 0.500 |

## Conclusions
- Metadata-only stain: clearly weaker than image-only (0.126 vs 0.757)
- Metadata-only region: clearly weaker than image-only (0.490 vs 0.840)
- Multimodal fusion: likely worthwhile — metadata may provide complementary context.
