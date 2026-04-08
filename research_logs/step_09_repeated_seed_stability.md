# Step 9 — Repeated-Seed Stability

## Objective
Measure run-to-run stability and determine whether multimodal fusion provides a consistent benefit.

## Seeds
42, 52, 62

## Mean ± Std (main metrics)

### Stain test macro F1
                     mean     std
model                            
fusion             0.8084  0.0259
multi_task         0.7813  0.0397
single_task_stain  0.8093  0.0090

### Region test macro F1
          mean  std
model              
fusion  0.8539  NaN

### CD3 F1
                     mean     std
model                            
fusion             0.5632  0.0969
multi_task         0.5220  0.1428
single_task_stain  0.5804  0.0366

## Per-seed results (summary)
               model  seed  val_stain_acc  val_stain_f1  test_stain_acc  test_stain_f1  val_region_acc  val_region_f1  val_region_roc  test_region_acc  test_region_f1  test_region_roc    cd3_f1  best_epoch
0  single_task_stain    42       0.815315      0.810369        0.805310       0.799279             NaN            NaN             NaN              NaN             NaN              NaN  0.542373          15
1         multi_task    42       0.774775      0.772729             NaN       0.808490        0.837838       0.837627        0.928415              NaN             NaN              NaN  0.606061          14
2             fusion    42            NaN           NaN        0.838279       0.838279             NaN            NaN             NaN              NaN             NaN              NaN  0.666667          20
3  single_task_stain    52       0.815315      0.810532        0.818584       0.816836             NaN            NaN             NaN              NaN             NaN              NaN  0.583333          14
4         multi_task    52       0.792793      0.787623             NaN       0.799534        0.842342       0.841954        0.902037              NaN             NaN              NaN  0.602740          10
5             fusion    52            NaN           NaN        0.792697       0.792697             NaN            NaN             NaN              NaN             NaN              NaN  0.474576          15
6  single_task_stain    62       0.797297      0.793436        0.814159       0.811708             NaN            NaN             NaN              NaN             NaN              NaN  0.615385          17
7         multi_task    62       0.783784      0.775194             NaN       0.735757        0.824324       0.823720        0.925331              NaN             NaN              NaN  0.357143          10
8             fusion    62       0.783784      0.781558        0.800885       0.794142        0.846847       0.846797        0.908774         0.853982        0.853911         0.911341  0.548387          10

## CD3 by model/seed
               model  seed        f1
0  single_task_stain    42  0.542373
1         multi_task    42  0.606061
2             fusion    42  0.666667
3  single_task_stain    52  0.583333
4         multi_task    52  0.602740
5             fusion    52  0.474576
6  single_task_stain    62  0.615385
7         multi_task    62  0.357143
8             fusion    62  0.548387

## Analysis
- Fusion vs single-task stain: 0.8084 ± 0.0259 vs 0.8093 ± 0.0090
- Fusion vs multi-task stain: 0.8084 vs 0.7813
- Fusion CD3: 0.5632 ± 0.0969 vs multi-task 0.5220 ± 0.1428
- Fusion consistently better on stain: False
- Fusion consistently better on CD3: True
- Fusion stable (std < 0.05): True

## Final recommendation
Fusion shows occasional gains but variance is high — consider more seeds or image-only.
