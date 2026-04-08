"""Configuration constants for CRC-ICM-v1 training scaffold."""

from pathlib import Path

# Paths (relative to project root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Main cohort
N_PATIENTS = 130

# Label config
STAIN_LABELS = ["HE", "CD3", "CD8", "CD45RO", "PD1", "LAG3", "TIM3"]
REGION_PRIMARY = ["CT", "IM"]  # 2-class
REGION_SECONDARY = ["CT", "IM", "N"]  # 3-class

# Safe metadata features (exclude leakage, high-missingness)
# Column names as in master_table; handle newlines in LVI/VI/LI
METADATA_FEATURES = [
    "Sex",
    "Age",
    "Tumor Location",
    "Tumor Size (cm)",
    "Tumor Type",
    "Histological Grade ",
    "T Stage",
    "N  Stage",
    "Lymph Node Involvement",
    "M Stage",
    "TNM Stage",
    "LVI\nLymphovascular Invasion",
    "Perineural Invasion",
    "Tumor Budding",
    "TLS",
    "Total TILs Tumor",
]

# Numeric vs categorical (for preprocessing)
METADATA_NUMERIC = ["Age", "Tumor Size (cm)", "Total TILs Tumor"]
METADATA_CATEGORICAL = [
    "Sex",
    "Tumor Location",
    "Tumor Type",
    "Histological Grade ",
    "T Stage",
    "N  Stage",
    "Lymph Node Involvement",
    "M Stage",
    "TNM Stage",
    "LVI\nLymphovascular Invasion",
    "Perineural Invasion",
    "Tumor Budding",
    "TLS",
]

# Image config
IMG_SIZE = (224, 224)
IMG_MEAN = [0.485, 0.456, 0.406]
IMG_STD = [0.229, 0.224, 0.225]

# Split
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_STATE = 42
