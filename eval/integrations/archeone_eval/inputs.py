"""Build isolated inference requests from benchmark dataset samples.

Only the dataset's annotation parsing and ignore handling are reused: each
sample already holds the retained (non-ignored) GT boxes in original image
pixels plus the original image path and intrinsics.  The reference image
resize/normalize/pad transforms are deliberately bypassed; ms-swift performs its
own image preprocessing.  GT 3D fields never enter a request.  The only 3-D wire
protocol is the nine-value ``bbox_3d`` format defined in ``geometry.py``.
"""
from __future__ import annotations

import random
from collections import defaultdict
from typing import Any

import numpy as np

SYSTEM_PROMPT = (
    "You are an expert in 3D object detection. The camera coordinate system has "
    "the X-axis pointing right, Y-axis downward, and Z-axis forward, with the "
    "origin at the camera; this is also the world coordinate system (extrinsic "
    "matrix [[1,0,0,0],[0,1,0,0],[0,0,1,0]]). Output each 3D bounding box in "
    "valid JSON format as: [{\"bbox_3d\":[x_center, y_center, z_center, "
    "x_size, y_size, z_size, roll, pitch, yaw],\"label\":\"category\"}], "
    "where centers are in meters in camera coordinates, sizes are in meters "
    "along XYZ when rotation is zero, and roll/pitch/yaw are Euler angles "
    "normalized to (-1, 1)."
)

# Mirrors the test collator (configs/base/data.py: text_collate_fn).
MAX_LABEL_PROMPTS_PER_IMAGE = 50


def task_messages(task: str, depth_mode: str, intrinsic: list, name: str) -> list[dict]:
    """Training-compatible wording; coordinates travel through metadata slots.

    The model's normalized Euler angles are decoded by ``geometry.py`` using
    radians = normalized angle * pi.
    """
    if task == "natural_language":
        # Reuse evaluation message formats; no language subtype is required at the CLI.
        if name.endswith("?"):
            task = "knowledge_reasoning"
        elif name.lower().startswith(("all ", "locate all ")):
            # Spatial prompts on the project page already include the verb.
            if name.lower().startswith("locate all "):
                name = name[len("locate "):]
            task = "spatial_reasoning"
        else:
            task = "category_free_description"
    prefix = "<image>\n" + ("<depth>\n" if depth_mode == "with_depth" else "")
    # Prepared language-task RGB requests retain the empty depth line.
    if depth_mode == "wo_depth" and task not in {"box", "point", "label"}:
        prefix += "\n"
    text = prefix + f"The camera intrinsic matrix is K = {intrinsic}. "
    answer = (
        '`[{"bbox_3d":[x_center, y_center, z_center, x_size, y_size, '
        'z_size, roll, pitch, yaw], "label":"category"}]`.'
    )
    if task == "box":
        text += (
            "The target object is indicated by the 2D bounding box <bbox> in the "
            "original image pixel coordinate system (origin at the top-left, x "
            "points right, y points downward; box format is [x1, y1, x2, y2]). "
            "Locate the single boxed object and provide its 3D bounding box in "
            "camera coordinates. Please format your answer as a JSON array with "
            "exactly one object: "
        )
    elif task == "point":
        text += (
            "The target object is indicated by the 2D point coordinate <point> in "
            "the original image pixel coordinate system (origin at the top-left, "
            "x points right, y points downward). Locate the single object "
            "containing this point and provide its 3D bounding box in camera "
            "coordinates. Please format your answer as a JSON array with exactly "
            "one object: "
        )
    elif task in {"category_aware_description", "category_free_description", "knowledge_reasoning", "spatial_reasoning"}:
        if task == "spatial_reasoning":
            multiple = name.lower().startswith("all ")
            target = "their 3D bounding boxes" if multiple else "its 3D bounding box"
            count = "all matching entries" if multiple else "exactly one matching entry"
            text += (f"Locate {name}, and provide {target} in camera coordinates. "
                     f"Please format your answer as a JSON array containing {count}: ")
        else:
            if task == "knowledge_reasoning" and name.rstrip().endswith("?"):
                text += (f'Answer the following question about the image: "{name}" '
                         "Then provide the target object's 3D bounding box in camera coordinates. ")
            else:
                text += (f'Locate the object described as "{name}" and provide its 3D bounding box '
                         'in camera coordinates. ')
            text += "Please format your answer as a JSON array with exactly one object: "
    elif task == "label":
        text += (
            f"Locate all instances of {name} and provide their 3D bounding boxes "
            "in camera coordinates. Order the output JSON array from left to "
            "right in the image; if objects have similar horizontal positions, "
            "order them from near to far by camera depth. Please format your "
            "answer as a JSON array: "
        )
    else:
        raise ValueError(f"Unknown grounding task: {task}")
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text + answer}]


def _prompt_specs(sample: dict, task: str, rng: random.Random) -> list[tuple[int, list[float] | None]]:
    """Return ``(class_id, box)`` per prompt from the retained GT of one sample.

    box/point: one prompt per retained GT box, like the oracle collator.
    label: one prompt per present category, like the test collator, including
    its random truncation beyond ``MAX_LABEL_PROMPTS_PER_IMAGE`` categories.
    """
    boxes = np.asarray(sample["boxes2d"], dtype=np.float64).reshape(-1, 4)
    class_ids = [int(c) for c in np.asarray(sample["class_ids"]).reshape(-1)]
    if task in {"box", "point"}:
        return [(cid, [float(v) for v in box]) for cid, box in zip(class_ids, boxes)]
    by_category = defaultdict(list)
    for index, cid in enumerate(class_ids):
        by_category[cid].append(index)
    categories = list(by_category)
    if len(categories) > MAX_LABEL_PROMPTS_PER_IMAGE:
        rng.shuffle(categories)
        categories = categories[:MAX_LABEL_PROMPTS_PER_IMAGE]
    return [(cid, None) for cid in categories]


def build_requests(
    sample: dict,
    *,
    task: str,
    depth_mode: str,
    image_path: str,
    categories: list[str],
    depth_path: str | None = None,
    rng: random.Random | None = None,
) -> list[dict[str, Any]]:
    """Build one request per prompt of a dataset sample, with no GT leakage.

    ``class_id`` is the dataset's own ``det_map`` ID, the form the config's
    evaluator expects.
    """
    if task not in {"box", "point", "label"} or depth_mode not in {"with_depth", "wo_depth"}:
        raise ValueError("task must be box/point/label and depth_mode must be with_depth/wo_depth")
    if depth_mode == "with_depth" and depth_path is None:
        raise ValueError(f"with_depth requires a depth file for image_id={sample['img_id']!r}")
    intrinsic = np.asarray(sample["img"]["K"], dtype=np.float32)
    if intrinsic.shape != (3, 3) or not np.isfinite(intrinsic).all():
        raise ValueError(f"Invalid intrinsics for image_id={sample['img_id']!r}")
    intrinsic = intrinsic.tolist()
    requests = []
    specs = _prompt_specs(sample, task, rng or random.Random(0))
    for prompt_index, (class_id, box) in enumerate(specs):
        name = categories[class_id]
        point = None if box is None else [(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0]
        # The reference box JSONL carries both the box and its source point in
        # meta_info even though only <bbox> appears in the text; the prompt
        # encoder consumes both coordinate slots.
        messages = task_messages(task, depth_mode, intrinsic, name)
        encode_input = {
            "messages": messages,
            "images": [image_path],
            "depths": [depth_path] if depth_mode == "with_depth" else [],
            "camera_intrinsic": intrinsic,
            "input_bbox_2d": box if task == "box" else None,
            "input_point_2d": point,
        }
        requests.append({"prompt_index": prompt_index, "class_id": class_id,
                         "category": name, "encode_input": encode_input})
    return requests
