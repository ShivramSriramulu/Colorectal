"""Label mapping utilities for stain and region classification."""

from pathlib import Path
import json

from .config import STAIN_LABELS, REGION_PRIMARY, REGION_SECONDARY


def build_stain_map() -> dict[str, int]:
    """Map stain label -> index (0..6)."""
    return {s: i for i, s in enumerate(STAIN_LABELS)}


def build_region_primary_map() -> dict[str, int]:
    """Map region label -> index for CT vs IM (2-class)."""
    return {r: i for i, r in enumerate(REGION_PRIMARY)}


def build_region_secondary_map() -> dict[str, int]:
    """Map region label -> index for CT vs IM vs N (3-class)."""
    return {r: i for i, r in enumerate(REGION_SECONDARY)}


def get_label_maps() -> dict:
    """Return full label maps dict for JSON serialization."""
    return {
        "stain": build_stain_map(),
        "region_primary": build_region_primary_map(),
        "region_secondary": build_region_secondary_map(),
        "stain_labels": STAIN_LABELS,
        "region_primary_labels": REGION_PRIMARY,
        "region_secondary_labels": REGION_SECONDARY,
    }


def save_label_maps(path: Path) -> None:
    """Save label maps to JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(get_label_maps(), f, indent=2)


def load_label_maps(path: Path) -> dict:
    """Load label maps from JSON."""
    with open(path) as f:
        return json.load(f)
