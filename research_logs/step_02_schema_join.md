# Step 2 — Schema join and label audit

## Objective
Join image-derived labels with clinical metadata and audit label quality.

## Inputs
- outputs/file_inventory.csv
- CRC_ICM_v1_Clinical_Data.xlsx

## Label normalization
### Stain mapping
- HE_20x -> HE
- CD3 -> CD3
- CD8 -> CD8
- CD45RO -> CD45RO
- PD1 -> PD1
- LAG3 -> LAG3
- TIM3 -> TIM3

### Region mapping
- CT -> CT
- IM -> IM
- N -> N

## Required checks
- unique patients in images: 130
- unique patients in metadata: 136
- matched patients: 130
- unmatched image patients: 0
- unmatched metadata patients: 6
- sample counts per stain: {'CD3': 270, 'CD45RO': 262, 'CD8': 261, 'HE': 211, 'LAG3': 218, 'PD1': 215, 'TIM3': 205}
- sample counts per region: {'CT': 750, 'IM': 751, 'N': 141}
- missingness by metadata column: see audit table

## Key questions
### Why do image folders cover 133 patients while the dataset description mentions 136?
- Metadata has 136 rows; images have 133 patient folders.
- 6 patients have metadata but no images: 9414369, 94571, 948364, 9510843, 9513348, 956282.
- 0 patients have images but no metadata (after filtering to canonical labels; 3 image folders had only malformed labels and are excluded).

### Are any stain or region labels malformed?
- Variants (HE_20x_01, CD3_CT_1, CDRO45, LAG1, etc.) were normalized to canonical labels.

### Which metadata columns are safe candidate features for fusion?
- Candidate features: ['Sex', 'Age', 'Tumor Location', 'Tumor Size (cm)', 'Tumor Type', 'Histological Grade ', 'T Stage', 'N  Stage', 'Lymph Node Involvement', 'M Stage', 'TNM Stage', 'LVI\nLymphovascular Invasion', 'Perineural Invasion', 'Tumor Budding', 'TLS', 'Total TILs Tumor']

### Which columns risk target leakage?
- Leakage risk: Recurrence, Survival Status, Disease Free Survival (Days), Survival (Days), Reccurence Type, Metastasis

## Deliverables
- outputs/master_table.csv
- outputs/patient_summary.csv
- outputs/unmatched_images.csv
- outputs/unmatched_metadata.csv
- outputs/label_summary.csv
- outputs/metadata_audit.csv

## Confirmed findings
- Pathology Code links to image folders for 130 patients.
- Stain labels normalized to HE, CD3, CD8, CD45RO, PD1, LAG3, TIM3.
- Region labels: CT, IM, N (N retained).
- Master table has 1642 rows.

## Data issues discovered
- 0 image-only patients cannot be linked to outcomes.
- 6 metadata-only patients have no images.
- High missingness in Total TILs Normal (~60%).
- Some metadata columns contain "Unknown" values.

## Recommended label setup for modeling
- Use stain_label: HE, CD3, CD8, CD45RO, PD1, LAG3, TIM3.
- Use region_label: CT, IM, N.
- Exclude leakage-risk columns from features.

## Recommended next step
- Step 03: Final target definition, leakage-safe feature selection, patient-level train/val/test split design, grouped CV plan.
