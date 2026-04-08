# Step 6 — Image-only multi-task

## Val/test accuracy + macro F1 (stain head)
- Val: acc=0.7252, macro F1=0.7231
- Test: acc=0.7522, macro F1=0.7450

## Val/test accuracy + macro F1 + ROC-AUC (region head)
- Val: acc=0.8063, macro F1=0.8046, ROC-AUC=0.9009820631442252
- Test: acc=0.8230, macro F1=0.8223, ROC-AUC=0.9136904761904762

## Per-class stain F1
    class  precision    recall        f1  support
0      HE   1.000000  1.000000  1.000000       33
1     CD3   0.565217  0.393939  0.464286       33
2     CD8   0.600000  0.900000  0.720000       30
3  CD45RO   0.869565  0.714286  0.784314       28
4     PD1   0.618182  1.000000  0.764045       34
5    LAG3   0.850000  0.500000  0.629630       34
6    TIM3   0.962963  0.764706  0.852459       34

## CD3 improvement
- Single-task CD3 F1: 0.327
- Multi-task CD3 F1: 0.464
- Improved: True

## Region performance change
- Single-task test: acc=0.841, F1=0.840
- Multi-task test: acc=0.823, F1=0.822

## Top stain confusions (multi-task)
- CD3 -> CD8: 17
- LAG3 -> PD1: 16
- CD45RO -> CD3: 7
- TIM3 -> PD1: 5
- CD3 -> CD45RO: 3

## Training curves (3 epochs)
   epoch  train_loss  train_stain_acc  train_region_acc  val_loss  val_stain_acc  val_stain_macro_f1  val_region_acc  val_region_macro_f1  val_region_roc_auc  val_mean_f1
0      1    1.628514         0.556505          0.755935  1.290197       0.689189            0.670987        0.729730             0.727941            0.866407     0.699464
1      2    1.078439         0.728395          0.797721  1.244324       0.725225            0.723099        0.806306             0.804557            0.900982     0.763828
2      3    0.886982         0.764482          0.864198  1.214868       0.720721            0.715725        0.779279             0.779167            0.889538     0.747446

## Key conclusions
- Multi-task vs single-task stain: 0.745 vs 0.757
- Multi-task vs single-task region: 0.822 vs 0.840
- CD3: improved
