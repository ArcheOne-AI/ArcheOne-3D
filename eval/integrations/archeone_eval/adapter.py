"""Model generation behind the evaluation's box-inference contract."""
from __future__ import annotations

import json
import re

import numpy as np
import torch
from torch import nn

from grounding_eval.data_types import Det3DOut
from .geometry import box9d_to_corners, box9d_to_eval_box


def parse_boxes(text):
    """Parse a bbox JSON reply without importing the model dependencies."""
    def validate(items):
        valid = []
        for item in items:
            if not isinstance(item, dict) or not {"bbox_3d", "label"} <= item.keys():
                continue
            values = item["bbox_3d"]
            if not isinstance(values, list) or len(values) != 9:
                continue
            try:
                valid.append(dict(item, bbox_3d=[float(v) for v in values]))
            except (ValueError, TypeError):
                continue
        return valid

    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"```json\s*|```\s*", "", text)
    if text.strip().startswith("["):
        try:
            parsed = json.loads(text.strip())
            if isinstance(parsed, list):
                return validate(parsed)
        except json.JSONDecodeError:
            pass
    for match in re.finditer(r"\[\s*\{", text):
        depth = 0
        for end in range(match.start(), len(text)):
            depth += (text[end] == "[") - (text[end] == "]")
            if depth == 0:
                try:
                    parsed = json.loads(text[match.start():end + 1])
                    valid = validate(parsed) if isinstance(parsed, list) else []
                    if valid:
                        return valid
                except json.JSONDecodeError:
                    pass
                break
    decoder = json.JSONDecoder()
    records = []
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text, match.start())
            records.extend(validate([value]))
        except json.JSONDecodeError:
            continue
    return records


def parse_candidates(text):
    """``parse_boxes``: the JSON box candidates of one response."""
    return parse_boxes(text)


def project_box(corners, intrinsic, hw):
    k = np.asarray(intrinsic, dtype=np.float64)
    if k.shape != (3, 3) or not np.isfinite(k).all():
        raise ValueError("Expected finite original 3x3 camera intrinsics")
    if np.any(corners[:, 2] <= 1e-6):
        raise ValueError("3D box crosses or lies behind camera plane")
    projected = corners @ k.T
    xy = projected[:, :2] / projected[:, 2:3]
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    height, width = hw
    lo = np.clip(lo, 0, [width - 1, height - 1])
    hi = np.clip(hi, 0, [width - 1, height - 1])
    if not np.isfinite(xy).all() or np.any(hi <= lo):
        raise ValueError("Invalid projected 2D extent")
    return np.r_[lo, hi]


class ModelAdapter(nn.Module):
    """Return a one-image Det3DOut; GT geometry is never sent to generation."""

    def __init__(self, backend, *, task, depth_mode, microbatch_size=4):
        super().__init__()
        if task not in ("box", "point", "label") or depth_mode not in ("with_depth", "wo_depth"):
            raise ValueError("Unsupported task or depth mode")
        if microbatch_size < 1:
            raise ValueError("microbatch_size must be positive")
        self.backend = backend
        self.task = task
        self.depth_mode = depth_mode
        self.microbatch_size = microbatch_size
        self.last_records = []

    @torch.inference_mode()
    def forward(self, sample, *, image_path, categories, depth_path=None, rng=None):
        from .inputs import build_requests

        requests = build_requests(
            sample, task=self.task, depth_mode=self.depth_mode,
            image_path=image_path, categories=categories,
            depth_path=depth_path, rng=rng,
        )
        hw = (int(sample["img"]["height"]), int(sample["img"]["width"]))
        self.last_records = []
        predictions = []
        for start in range(0, len(requests), self.microbatch_size):
            group = requests[start:start + self.microbatch_size]
            responses = self.backend.generate([r["encode_input"] for r in group])
            if len(responses) != len(group):
                raise RuntimeError("Backend response count does not match requests")
            for request, response in zip(group, responses):
                encode_input = request["encode_input"]
                record = {k: v for k, v in request.items() if k != "encode_input"}
                record.update(
                    image_id=sample["img_id"], messages=encode_input["messages"],
                    response=response, image=image_path,
                    camera_intrinsic=encode_input["camera_intrinsic"],
                    depths=encode_input["depths"],
                    input_bbox_2d=encode_input["input_bbox_2d"],
                    input_point_2d=encode_input["input_point_2d"],
                    rejected=[], predictions=[], projection_warnings=[],
                )
                candidates = parse_candidates(response)
                record["parsed_count"] = len(candidates)
                for candidate in candidates:
                    try:
                        values = np.asarray(candidate["bbox_3d"], dtype=np.float64)
                        corners = box9d_to_corners(values)
                        if values[2] <= 0:
                            raise ValueError("Nonpositive center depth")
                        box3d = box9d_to_eval_box(values)
                        try:
                            box2d = project_box(corners, encode_input["camera_intrinsic"], hw)
                        except ValueError as error:
                            # 2D is only an evaluator-container field here. Do
                            # not discard a valid 3D prediction merely because
                            # a malformed/camera-crossing projection cannot be
                            # represented; 2D AP is never evaluated.
                            record["projection_warnings"].append(str(error))
                            box2d = np.array([0.0, 0.0, 1.0, 1.0])
                    except (TypeError, ValueError, OverflowError) as error:
                        record["rejected"].append(str(error))
                        continue
                    prediction = dict(box2d=box2d.tolist(), box3d=box3d.tolist(),
                                      score=1.0, class_id=int(request["class_id"]),
                                      generated_label=candidate.get("label"))
                    predictions.append(prediction)
                    record["predictions"].append(prediction)
                    if self.task in {"box", "point"}:
                        break
                self.last_records.append(record)

        def tensor(key, width=None, dtype=torch.float32):
            values = torch.tensor([p[key] for p in predictions], dtype=dtype)
            return [values.reshape(-1, width) if width else values.reshape(-1)]

        return Det3DOut(boxes=tensor("box2d", 4), boxes3d=tensor("box3d", 10),
                        scores=tensor("score"), class_ids=tensor("class_id", dtype=torch.long),
                        depth_maps=None)
