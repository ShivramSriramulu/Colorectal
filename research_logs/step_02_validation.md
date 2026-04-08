# CRC-ICM-v1 Step 02: Data Validation Report

## 1. Patient ID Linkage
- In metadata (Pathology Code): 136
- In images (folder names): 133
- **Linked (in both):** 131
- Metadata only (no images): 5
- Images only (no metadata): 2

- Metadata-only IDs: ['9414369', '94571', '948364', '9513348', '956282']
- Images-only IDs: ['9410544', '942204']

## 2. Stain and Region Coverage
- Unique stains (from filenames): ['CD3', 'CD3_CT', 'CD3_CT_1', 'CD3_CT_2', 'CD3_IM_01', 'CD3_IM_1', 'CD3_N_1', 'CD45RO', 'CD45RO_CT', 'CD45RO_CT_1', 'CD45RO_IM_1', 'CD45RO_N_1', 'CD8', 'CD8_', 'CD8_CT', 'CD8_CT_1', 'CD8_IM_1', 'CD8_N_1', 'CDRO45', 'CT', 'HE_20x', 'HE_20x_01', 'HE_20x_02', 'HE_20x_03', 'HE_20x_04', 'HE_CT_20x_02', 'HE_IM_20x_01', 'LAG1', 'LAG3', 'LAG3_01', 'LAG3_02', 'LAG3_03', 'LAG3_04', 'LAG3_05', 'LAG3_06', 'LAG3_CT_02', 'LAG3_IM_01', 'LAG3_IM__01', 'PD1', 'PD1_01', 'PD1_02', 'PD1_03', 'PD1_04', 'PD1_CT_02', 'PD1_IM_01', 'PD1_IM_02', 'PD1_x', 'TIM3', 'TIM3_01', 'TIM3_02', 'TIM3_03', 'TIM3_04', 'TIM3_05', 'TIM3_06', 'TIM3_07', 'TIM3_08', 'TIM3_CT_02', 'TIM3_IM_01', 'TIM3_x', 'TIM3_x1', 'TIM3_x2']
- Unique regions (from filenames): ['CT', 'IM', 'N']
- Patients with images: 133

## 3. Outputs
- `outputs/patient_linkage.csv` — linkage status per patient ID
- `outputs/stain_region_coverage.csv` — stains and regions per patient
- `outputs/coverage_matrix.csv` — patient × stain_region presence matrix

## Summary

### Confirmed findings
- Pathology Code links to image folders for 131 patients.
- 5 patients have metadata but no images; 2 have images but no metadata.
- Core stains: CD3, CD45RO, CD8, HE_20x, LAG3, PD1, TIM3. Regions: CT, IM, N.

### Uncertain findings
- Some filenames have stain/region variants (e.g. _01, _02); coverage matrix uses core labels only.
- Images-only patients cannot be linked to clinical outcomes.

### Recommended next step
- **Step 03:** Define analysis cohort (e.g. linked patients with complete stain/region coverage) and exploratory analysis plan.