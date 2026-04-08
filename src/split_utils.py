"""Patient-level split utilities with label balance preservation."""

from pathlib import Path
from typing import Literal

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

from .config import (
    TRAIN_RATIO,
    VAL_RATIO,
    TEST_RATIO,
    RANDOM_STATE,
    OUTPUTS_DIR,
    REGION_PRIMARY,
    REGION_SECONDARY,
)


def get_patient_stratum(df: pd.DataFrame, patient_id: str, region_col: str) -> str:
    """Get majority region for patient (for stratification)."""
    patient_rows = df[df["patient_id"] == patient_id]
    if patient_rows.empty:
        return "unknown"
    counts = patient_rows[region_col].value_counts()
    return counts.index[0]


def create_patient_split(
    df: pd.DataFrame,
    region_col: str = "region_label",
    region_type: Literal["primary", "secondary"] = "primary",
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    random_state: int = RANDOM_STATE,
) -> tuple[list[str], list[str], list[str]]:
    """
    Create patient-level train/val/test split.
    - No patient leakage (each patient in exactly one split).
    - Stratify by majority region per patient to preserve balance.
    - Returns (train_patients, val_patients, test_patients).
    """
    allowed = REGION_PRIMARY if region_type == "primary" else REGION_SECONDARY
    df_sub = df[df[region_col].isin(allowed)].copy()
    patients = df_sub["patient_id"].unique().tolist()

    # Build patient -> stratum (majority region)
    patient_strata = {}
    for pid in patients:
        patient_strata[pid] = get_patient_stratum(df_sub, pid, region_col)

    patient_df = pd.DataFrame({
        "patient_id": patients,
        "stratum": [patient_strata[p] for p in patients],
    })

    # First split: train vs (val+test)
    train_patients, rest_patients = train_test_split(
        patient_df["patient_id"].tolist(),
        train_size=train_ratio,
        stratify=patient_df["stratum"],
        random_state=random_state,
    )
    rest_df = patient_df[patient_df["patient_id"].isin(rest_patients)]

    # Second split: val vs test
    val_ratio_adj = val_ratio / (val_ratio + test_ratio)
    val_patients, test_patients = train_test_split(
        rest_df["patient_id"].tolist(),
        train_size=val_ratio_adj,
        stratify=rest_df["stratum"],
        random_state=random_state,
    )
    return train_patients, val_patients, test_patients


def assign_splits_to_df(
    df: pd.DataFrame,
    train_patients: list[str],
    val_patients: list[str],
    test_patients: list[str],
) -> pd.DataFrame:
    """Add split column to dataframe."""
    df = df.copy()
    split = []
    for pid in df["patient_id"]:
        pid_str = str(pid)
        if pid_str in train_patients:
            split.append("train")
        elif pid_str in val_patients:
            split.append("val")
        elif pid_str in test_patients:
            split.append("test")
        else:
            split.append("unassigned")
    df["split"] = split
    return df


def save_split_artifacts(
    df: pd.DataFrame,
    train_patients: list[str],
    val_patients: list[str],
    test_patients: list[str],
    output_dir: Path = OUTPUTS_DIR,
) -> None:
    """Save patient split assignments and train/val/test CSV files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Patient assignments
    assignments = []
    for p in train_patients:
        assignments.append({"patient_id": p, "split": "train"})
    for p in val_patients:
        assignments.append({"patient_id": p, "split": "val"})
    for p in test_patients:
        assignments.append({"patient_id": p, "split": "test"})
    pd.DataFrame(assignments).to_csv(output_dir / "patient_split_assignments.csv", index=False)

    # Split datasets
    df_with_split = assign_splits_to_df(df, train_patients, val_patients, test_patients)
    for split_name in ["train", "val", "test"]:
        subset = df_with_split[df_with_split["split"] == split_name]
        subset.drop(columns=["split"], errors="ignore").to_csv(
            output_dir / f"{split_name}_dataset.csv", index=False
        )

    # Summary
    summary = []
    for split_name, patients in [("train", train_patients), ("val", val_patients), ("test", test_patients)]:
        subset = df_with_split[df_with_split["split"] == split_name]
        summary.append({
            "split": split_name,
            "n_patients": len(patients),
            "n_images": len(subset),
        })
    pd.DataFrame(summary).to_csv(output_dir / "split_summary_detailed.csv", index=False)
