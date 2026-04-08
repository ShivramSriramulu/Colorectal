# Step 5 — Image-only baselines

## Stain
- Val accuracy: 0.7090
- Val macro F1: 0.6932
- Test accuracy: 0.7610
- Test macro F1: 0.7565

## Region
- Val accuracy: 0.8243
- Val macro F1: 0.8239
- Val ROC-AUC: 0.892703514325136
- Test accuracy: 0.8407
- Test macro F1: 0.8404
- Test ROC-AUC: 0.9110275689223057

## Per-class stain F1
    class  precision    recall        f1  support
0      HE   1.000000  1.000000  1.000000       33
1     CD3   0.692308  0.214286  0.327273       42
2     CD8   0.561404  0.842105  0.673684       38
3  CD45RO   0.630435  0.805556  0.707317       36
4     PD1   0.875000  0.823529  0.848485       34
5    LAG3   0.837838  0.911765  0.873239       34
6    TIM3   0.878788  0.852941  0.865672       34

## Top confusion pairs
- CD3 -> CD8: 18
- CD3 -> CD45RO: 15
- CD45RO -> CD8: 7
- CD8 -> CD3: 4
- PD1 -> LAG3: 3

## Run notes
- **This run used 3 epochs only** (due to CPU time limits).
- Results are **baseline-quality**, not final. Full 20-epoch run recommended.
- **stain_baseline_history.csv** needs regeneration in full run.
