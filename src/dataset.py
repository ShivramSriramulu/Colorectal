"""PyTorch dataset classes for CRC-ICM-v1."""

from pathlib import Path
from typing import Optional, Literal

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import DATA_ROOT, OUTPUTS_DIR
from .transforms import get_train_transforms, get_eval_transforms
from .utils import load_image


class ImageOnlyDataset(Dataset):
    """
    Image-only dataset. Returns (image_tensor, stain_idx) or (image_tensor, region_idx).
    """

    def __init__(
        self,
        df,
        image_root: Path,
        task: Literal["stain", "region_primary", "region_secondary"],
        label_map: dict,
        transform=None,
        file_path_col: str = "file_path",
    ):
        self.df = df.reset_index(drop=True)
        self.image_root = Path(image_root)
        self.task = task
        self.label_map = label_map
        self.transform = transform or get_eval_transforms()
        self.file_path_col = file_path_col
        self.label_col = "stain_label" if task == "stain" else "region_label"

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        path = self.image_root / row[self.file_path_col]
        img = load_image(path)
        img = self.transform(image=img)["image"]
        label = row[self.label_col]
        label_idx = self.label_map.get(label, 0)
        return img, label_idx


class MultiTaskDataset(Dataset):
    """
    Multi-task dataset. Returns (image_tensor, stain_idx, region_primary_idx, region_secondary_idx).
    All tasks use the same image.
    """

    def __init__(
        self,
        df,
        image_root: Path,
        stain_map: dict,
        region_primary_map: dict,
        region_secondary_map: dict,
        transform=None,
        file_path_col: str = "file_path",
        tasks: Optional[list[str]] = None,
    ):
        self.df = df.reset_index(drop=True)
        self.image_root = Path(image_root)
        self.stain_map = stain_map
        self.region_primary_map = region_primary_map
        self.region_secondary_map = region_secondary_map
        self.transform = transform or get_eval_transforms()
        self.file_path_col = file_path_col
        self.tasks = tasks or ["stain", "region_primary", "region_secondary"]

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, int, int]:
        row = self.df.iloc[idx]
        path = self.image_root / row[self.file_path_col]
        img = load_image(path)
        img = self.transform(image=img)["image"]
        stain_idx = self.stain_map.get(row["stain_label"], 0)
        region_primary_idx = self.region_primary_map.get(row["region_label"], -1)
        region_secondary_idx = self.region_secondary_map.get(row["region_label"], -1)
        return img, stain_idx, region_primary_idx, region_secondary_idx


class MultimodalMultiTaskDataset(Dataset):
    """
    Multimodal + multi-task. Returns (image_tensor, metadata_vec, stain_idx, region_primary_idx, region_secondary_idx).
    """

    def __init__(
        self,
        df,
        image_root: Path,
        metadata_matrix: np.ndarray,
        patient_to_meta_idx: dict,
        stain_map: dict,
        region_primary_map: dict,
        region_secondary_map: dict,
        transform=None,
        file_path_col: str = "file_path",
    ):
        self.df = df.reset_index(drop=True)
        self.image_root = Path(image_root)
        self.metadata_matrix = metadata_matrix
        self.patient_to_meta_idx = patient_to_meta_idx
        self.stain_map = stain_map
        self.region_primary_map = region_primary_map
        self.region_secondary_map = region_secondary_map
        self.transform = transform or get_eval_transforms()
        self.file_path_col = file_path_col

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int, int, int]:
        row = self.df.iloc[idx]
        path = self.image_root / row[self.file_path_col]
        img = load_image(path)
        img = self.transform(image=img)["image"]
        pid = str(row["patient_id"])
        meta_idx = self.patient_to_meta_idx.get(pid, 0)
        meta_vec = torch.from_numpy(self.metadata_matrix[meta_idx].astype(np.float32))
        stain_idx = self.stain_map.get(row["stain_label"], 0)
        region_primary_idx = self.region_primary_map.get(row["region_label"], -1)
        region_secondary_idx = self.region_secondary_map.get(row["region_label"], -1)
        return img, meta_vec, stain_idx, region_primary_idx, region_secondary_idx
