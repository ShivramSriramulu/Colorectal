# Step 4 — Training scaffold

## Objective
Prepare the project for modeling with reproducible preprocessing, metadata encoding, and patient-level splits.

## Main cohort
- 130 linked patients

## Tasks
- Stain classification: 7 classes
- Region classification primary: CT vs IM
- Region classification secondary: CT vs IM vs N

## Safe metadata features
- Sex, Age, Tumor Location, Tumor Size (cm), Tumor Type, Histological Grade
- T Stage, N Stage, Lymph Node Involvement, M Stage, TNM Stage
- LVI Lymphovascular Invasion, Perineural Invasion, Tumor Budding, TLS, Total TILs Tumor

## Preprocessing
### Images
- resize to 224x224
- moderate augmentation
- normalization

### Metadata
- numeric: median impute + standardize
- categorical: mode impute + one-hot encode

## Outputs
- outputs/label_maps.json
- outputs/metadata_preprocessor.pkl
- outputs/patient_split_assignments.csv
- outputs/train_dataset.csv, val_dataset.csv, test_dataset.csv
- outputs/split_summary_detailed.csv

## Required checks
- No patient leakage: verified (0 overlap across splits)
- Batch loading: run notebook with torch/albumentations installed
- Image tensor shape: [B, 3, 224, 224]
- Metadata vector dimension: 33

## Split imbalance
- Region (CT vs IM) is well balanced in train/val/test.
- Stain distribution varies by split; consider stratified sampling if needed.

## Final split counts
| Split | Images | Patients |
|-------|--------|----------|
| Train | 1147 | 91 |
| Val   | 244 | 19 |
| Test  | 251 | 20 |

## Metadata vector dimensionality
- 33 features

## Dataset class verification
- ImageOnlyDataset: OK
- MultiTaskDataset: OK
- MultimodalMultiTaskDataset: OK
- No patient leakage

## Recommended next step
- Step 5: Image-only baselines, optimizer/scheduler/metrics, training notebook structure.
