"""Utility functions."""

from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image

from .config import DATA_ROOT


def load_image(path: Union[str, Path]) -> np.ndarray:
    """Load image as RGB numpy array (H, W, 3)."""
    path = Path(path)
    full_path = DATA_ROOT / path if not path.is_absolute() else path
    img = Image.open(full_path).convert("RGB")
    return np.array(img)
