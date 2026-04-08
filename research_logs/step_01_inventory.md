# CRC-ICM-v1 Step 01: Data Inventory Report

## 1. Dataset Structure
- Dataset root: `/Users/shivramsriramulu/Downloads/Colorectal Cancer Immune Cell Markers`
- Total files collected: 1757

## 2. Folder Tree Summary
- `CRC_ICM_v1_Clinical_Data.xlsx/`: 1 files
- `CRC_ICM_v1_Images/`: 1756 files
- Patient subdirectories in CRC_ICM_v1_Images: 133

## 3. Image Extensions
- `.jpg`: 1756
- `.xlsx`: 1

## 4. Spreadsheet Files
- `CRC_ICM_v1_Clinical_Data.xlsx`

## 5. Metadata Columns

### CRC_ICM_v1_Clinical_Data.xlsx :: CRC ICM v1 Clinical Data
- No.
- Pathology Code
- Recurrence
- Disease Free Survival (Days)
- Survival (Days)
- Survival Status
- Sex
- Age
- Tumor Location
- Tumor Side
- Tumor Size (cm)
- Tumor Type
- Histological Grade 
- T Stage
- N  Stage
- Lymph Node Involvement
- M Stage
- TNM Stage
- LVI
Lymphovascular Invasion
- VI
Vascular Invasion
- LI
Lymphatic Invasion
- Perineural Invasion
- Tumor Configuration
- Margine Involvement
- Tumor Budding
- Familial Hx
- Reccurence Type
- Metastasis
- TLS
- Total TILs Tumor
- Total TILs Normal

### CRC_ICM_v1_Clinical_Data.xlsx :: Description
- Row Color
- Description

## 6. Possible Patient/Stain/Region Columns
- Patient ID (metadata): ['Pathology Code', 'Tumor Side']
- Stain (metadata): []
- Region (metadata): ['Tumor Location', 'Total TILs Normal']
- Patient ID (filenames): First numeric part of path/filename
- Stain (filenames): Middle part of {patient}_{stain}_{region}.jpg
- Region (filenames): CT, IM, N when present

## 7. File Inventory
- Rows: 1756
- Columns: file_path, filename, possible_patient_id, possible_stain_label, possible_region_label

## Summary

### Confirmed findings
- Dataset contains clinical metadata (xlsx) and histology images (jpg) organized by patient ID folders.
- Image filenames follow `{patient_id}_{stain}_{region}.jpg` pattern; stain and region are visible in filenames.
- Metadata has a `Pathology Code` column that matches folder names (patient IDs).

### Uncertain findings
- Some filenames have numeric suffixes (e.g. `_01`, `_02`) or typos (e.g. `CDRO45`, `LAG1`); exact stain/region mapping may need manual review.
- `Total TILs Normal` has ~60% missing values; coverage varies by patient.
- No formal documentation file (README, PDF) was found in the dataset root.

### Recommended next step
- **Step 02:** Validate patient ID linkage between metadata and images (Pathology Code vs folder names), then explore stain/region coverage per patient.