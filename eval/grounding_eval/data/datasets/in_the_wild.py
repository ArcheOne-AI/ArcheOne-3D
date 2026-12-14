"""In-The-Wild 3D dataset (COCO/LVIS/Objects365 with human-annotated 3D boxes)."""

from __future__ import annotations

import json
import os

import numpy as np

from vis4d.common.typing import ArgsType, DictStrAny
from vis4d.data.const import CommonKeys as K

from .coco3d import COCO3DDataset

_SOURCE_KEY_TO_PREFIX = {
    "coco/val": "coco_val",
    "coco/train": "coco_train",
    "obj365/val": "obj365_val",
    "obj365/train": "obj365_train",
    "v3det/train": "v3det_train",
}


def _get_source_key_from_file_path(file_path: str) -> str:
    """Infer v4_depth source key from image file_path.

    Handles both absolute and relative paths:
      images/coco_train/X.jpg              -> "coco/train"
      images/v3det_train/Q.../X.jpg        -> "v3det/train"
    """
    if "/v3det_train/" in file_path:
        return "v3det/train"
    elif "coco/val2017" in file_path or "/coco_val/" in file_path:
        return "coco/val"
    elif "coco/train2017" in file_path or "/coco_train/" in file_path:
        return "coco/train"
    elif (
        ("obj365" in file_path and "/train/" in file_path)
        or "/obj365_train/" in file_path
    ):
        return "obj365/train"
    else:
        return "obj365/val"


def _get_formatted_id_from_file_path(file_path: str) -> str:
    """Extract zero-padded 12-digit image ID from file path."""
    basename = file_path.split("/")[-1]  # e.g. 000000000724.jpg
    return (
        basename.replace(".jpg", "")
        .replace("obj365_val_", "")
        .replace("obj365_train_", "")
    )


def load_in_the_wild_class_map(
    annotation_path: str = "data/in_the_wild/annotations/InTheWild_val.json",
) -> dict[str, int]:
    """Load class map from InTheWild annotation file.

    Returns a mapping from category name to category ID (0-indexed alphabetical).

    Args:
        annotation_path: Path to the InTheWild annotation JSON file.

    Returns:
        dict mapping category name to annotation category ID.
    """
    cache_path = annotation_path.replace(".json", "_class_map.json")
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            return json.load(f)
    with open(annotation_path) as f:
        data = json.load(f)
    class_map = {cat["name"]: cat["id"] for cat in data["categories"]}
    return class_map


class InTheWild3DDataset(COCO3DDataset):
    """In-The-Wild 3D dataset with 800+ open-vocabulary categories.

    Human-annotated 3D bounding boxes on COCO val2017, LVIS (COCO train2017),
    and Objects365 val images.

    Annotations converted from human_annotated_val_full2d.json to Omni3D
    COCO3D format using scripts/in_the_wild/convert_in_the_wild.py.
    Camera intrinsics are scaled back to original image resolution (non-SR).

    Depth maps are from v4_depth (SR 1024-long-edge .npy, mm units),
    resized to original image resolution on load.
    """

    def __init__(
        self,
        class_map: dict[str, int],
        max_depth: float = 100.0,
        per_image_categories: bool = False,
        **kwargs: ArgsType,
    ) -> None:
        """Creates an instance of the class.

        Args:
            class_map: Mapping from category name to category ID.
            max_depth: Maximum depth in meters (clip beyond this).
            per_image_categories: If True, boxes2d_names only contains
                the GT categories present in each image. Required for
                GDino/3D-MOOD eval (avoids BERT truncation with 1246
                categories). Must be False for the text-prompt path (collator indexes
                boxes2d_names by global cat_id).
        """
        super().__init__(
            class_map=class_map,
            det_map=class_map,
            max_depth=max_depth,
            **kwargs,
        )
        self.per_image_categories = per_image_categories

    def __getitem__(self, idx: int):
        """Get single sample, optionally with per-image category filtering."""
        data_dict = super().__getitem__(idx)
        if self.per_image_categories:
            class_ids_in_img = data_dict[K.boxes2d_classes]
            if len(class_ids_in_img) > 0:
                unique_global_ids = sorted(set(class_ids_in_img.tolist()))
                data_dict[K.boxes2d_names] = [
                    self.categories[gid] for gid in unique_global_ids
                ]
            else:
                data_dict[K.boxes2d_names] = []

        return data_dict

    def get_depth_filenames(self, img: DictStrAny) -> str | None:
        """Return path to the .npz depth file for this image.

        Depth files are stored as:
          {data_root}/depth/{split}/{source_prefix}_{formatted_id}.npz
        where split is inferred from dataset_name (val/test/train_*).
        """
        file_path = img["file_path"]
        source_key = _get_source_key_from_file_path(file_path)
        source_prefix = _SOURCE_KEY_TO_PREFIX.get(source_key)
        if source_prefix is None:
            return None
        if "formatted_id" in img:
            formatted_id = img["formatted_id"]
        else:
            formatted_id = _get_formatted_id_from_file_path(file_path)

        # Infer depth split directory from dataset_name
        ds = self.dataset_name.lower()
        if "test" in ds:
            split = "test"
        elif "val" in ds:
            split = "val"
        elif "v3det" in ds:
            if "synthetic" in ds:
                split = "v3det_synthetic"
            else:
                split = "v3det_human"
        elif "synthetic" in ds:
            split = "train_synthetic"
        else:
            split = "train_human"

        depth_path = os.path.join(
            self.data_root, "depth", split,
            f"{source_prefix}_{formatted_id}.npz",
        )
        return depth_path if os.path.exists(depth_path) else None

    def get_depth_map(self, sample: DictStrAny) -> np.ndarray:
        """Load .npz depth and convert to meters."""
        depth_data = np.load(sample["depth_filename"])
        depth = depth_data["depth"].astype(np.float32)  # (H, W)

        # Convert mm -> meters
        depth = depth / 1000.0

        # Clip to max_depth
        depth[depth > self.max_depth] = 0.0

        return depth
