"""Run prepared ChatML requests; score against their paired ground_truth.json."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch.distributed as dist

from .adapter import parse_candidates, project_box
from .backend import ModelBackend
from .geometry import box9d_to_corners, box9d_to_eval_box
from .paths import relative, run_paths
from .run import (
    _distributed,
    _finish_rank,
    _input_limits,
    _jsonable,
    _read_shards,
    _sample_keys,
    _wait_for_ranks,
    _write_jsonl,
    _write_sample_ids,
)

DEFAULT_CONFIG = "configs/in_the_wild/jsonl.py"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--requests-jsonl", type=Path, required=True,
                   help="Prepared ChatML request file")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--inference-py", required=True)
    p.add_argument("--ground-truth", type=Path, required=True, help="Paired COCO3D annotation file")
    p.add_argument("--config", default=DEFAULT_CONFIG,
                   help="Reference eval config supplying evaluator callbacks")
    p.add_argument("--depth-mode", choices=("with_depth", "wo_depth"), default="wo_depth",
                   help="Rows carry depths only when the JSONL has <depth> tags")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=4, help="Prompt microbatch size")
    p.add_argument("--prompt-style", choices=("box_prompt_with_description", "description"),
                   default="box_prompt_with_description")
    p.add_argument("--prediction-mode", choices=("first", "all"), default="first")
    p.add_argument("--max-rows", type=int, help="Smoke-test subset")
    p.add_argument("--sample-fraction", type=float,
                   help="Evaluate this fraction of the rows; scoring uses the same images' GT")
    p.add_argument("--local-rank", type=int, default=int(os.environ.get("LOCAL_RANK", 0)))
    return p.parse_args(argv)


def _row_key(row: dict[str, Any]) -> tuple[str, Any]:
    meta = row.get("meta_info") or {}
    return meta.get("source_annotation_json", "jsonl"), meta.get("image_id")


def _load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _image_path(row: dict[str, Any]) -> str:
    path = Path(row["images"][0])
    if path.is_absolute():
        return relative(path)
    return relative(Path(os.environ["ARCHEONE_BENCH_ROOT"]) / path)


def _depth_path(row: dict[str, Any]) -> str | None:
    meta = row["meta_info"]
    paths = meta.get("depth_paths") or []
    if not paths:
        return None
    path = Path(paths[0])
    return relative(path if path.is_absolute() else Path(os.environ["ARCHEONE_BENCH_ROOT"]) / path)


def _encode_input(row: dict[str, Any], depth_mode: str,
                  prompt_style: str) -> dict[str, Any]:
    """Pass the row through; the prompt is used verbatim."""
    meta = row.get("meta_info") or {}
    intrinsic = meta.get("camera_intrinsic")
    if intrinsic is None:
        raise ValueError(f"row {row.get('id')!r} has no camera_intrinsic")
    bbox = meta.get("input_bbox_2d") or meta.get("bbox_xyxy")
    if prompt_style == "box_prompt_with_description" and bbox is None:
        raise ValueError(f"row {row.get('id')!r} has no box prompt coordinate")
    if prompt_style == "description":
        bbox = None
    depths = []
    if depth_mode == "with_depth":
        depth = _depth_path(row)
        if depth is None:
            raise ValueError(f"row {row.get('id')!r} has no depth for --depth-mode with_depth")
        depths = [depth]
    return {
        "messages": [m for m in row["messages"] if m["role"] != "assistant"],
        "images": [_image_path(row)],
        "depths": depths,
        "camera_intrinsic": intrinsic,
        "input_bbox_2d": list(bbox) if bbox is not None else None,
        "input_point_2d": None,
    }


def _prediction(row: dict[str, Any], response: str, intrinsic: Any,
                name_to_id: dict[str, int],
                prediction_mode: str = "first") -> tuple[dict[str, Any], dict[str, Any]]:
    """Decode one response into the evaluator container plus a request record."""
    meta = row.get("meta_info") or {}
    name = meta.get("category_name")
    # The evaluator's own det_map decides the id space; a category outside it
    # cannot be scored, so keep the row but flag it.
    class_id = int(name_to_id.get(name, -1))
    hw = (int(meta["image_height"]), int(meta["image_width"]))

    record = {
        "row_id": row.get("id"),
        "image_id": meta.get("image_id"),
        "category_name": name,
        "class_id": class_id,
        "messages": row["messages"],
        "response": response,
        "parsed_count": 0,
        "rejected": [],
        "predictions": [],
        "projection_warnings": [],
    }
    predictions = []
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
                box2d = project_box(corners, np.asarray(intrinsic, dtype=np.float64), hw)
            except ValueError as error:
                # 2D is only an evaluator-container field; 2D AP is not scored.
                record["projection_warnings"].append(str(error))
                box2d = np.array([0.0, 0.0, 1.0, 1.0])
        except (TypeError, ValueError, OverflowError) as error:
            record["rejected"].append(str(error))
            continue
        candidate_class_id = class_id
        if prediction_mode == "all":
            label = candidate.get("label")
            if "label" in candidate:
                candidate_class_id = name_to_id.get(label, -1)
            else:
                # Generated rows without a label: use the requested category.
                # Spatial rows name a single target category.
                categories = {t.get("category_name") for t in meta.get("targets") or []}
                label = name if name is not None else (categories.pop() if len(categories) == 1 else None)
                candidate_class_id = name_to_id.get(label, -1)
            if candidate_class_id < 0:
                record["rejected"].append(f"Unknown generated category: {label!r}")
                continue
        prediction = dict(box2d=box2d.tolist(), box3d=box3d.tolist(),
                          score=1.0, class_id=candidate_class_id,
                          generated_label=candidate.get("label"))
        predictions.append(prediction)
        record["predictions"].append(prediction)
        if prediction_mode == "first":
            break
    record["rejected"] = _jsonable(record["rejected"])
    record["predictions"] = _jsonable(record["predictions"])
    payload = {
        "row_id": row.get("id"),
        "dataset_name": meta.get("source_annotation_json", "jsonl"),
        "image_id": meta.get("image_id"),
        "class_id": class_id,
        "boxes": [p["box2d"] for p in predictions],
        "boxes3d": [p["box3d"] for p in predictions],
        "scores": [p["score"] for p in predictions],
        "class_ids": [p["class_id"] for p in predictions],
    }
    return payload, record


def main(argv=None):
    args = parse_args(argv)
    args.requests_jsonl = Path(relative(args.requests_jsonl))
    args.ground_truth = Path(relative(args.ground_truth))
    args.output_dir = Path(relative(args.output_dir))
    if args.batch_size < 1 or args.max_new_tokens < 1:
        raise ValueError("--batch-size and --max-new-tokens must be positive")
    rank, world = _distributed(args.local_rank)

    # Rank shards are merged from here at the end; clear those of an earlier run.
    partial_dir = args.output_dir / "partial"
    partial_dir.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        for path in [*partial_dir.glob("*.rank*.jsonl"), *partial_dir.glob("done.rank*")]:
            path.unlink()
    if dist.is_initialized():
        dist.barrier()

    rows = _load_rows(args.requests_jsonl)
    if args.max_rows is not None:
        rows = rows[: args.max_rows]
    if args.sample_fraction is not None:
        chosen = _sample_keys([_row_key(row) for row in rows], args.sample_fraction)
        rows = [row for row in rows if _row_key(row) in chosen]
    local = rows[rank::world]

    # The evaluation config assigns model class indices in sorted-name order.
    with args.ground_truth.open(encoding="utf-8") as handle:
        names = sorted(category["name"] for category in json.load(handle)["categories"])
    name_to_id = {name: i for i, name in enumerate(names)}

    backend = ModelBackend(args.checkpoint, inference_py_path=args.inference_py,
                          max_new_tokens=args.max_new_tokens)

    payloads, records = [], []
    for start in range(0, len(local), args.batch_size):
        group = local[start : start + args.batch_size]
        encode_inputs, valid_rows = [], []
        for row in group:
            try:
                item = _encode_input(row, args.depth_mode, args.prompt_style)
            except ValueError as error:
                records.append({"row_id": row.get("id"), "error": str(error)})
                continue
            encode_inputs.append(item)
            valid_rows.append(row)
        if not encode_inputs:
            continue
        responses = backend.generate(encode_inputs)
        if len(responses) != len(encode_inputs):
            raise RuntimeError("Backend response count does not match requests")
        for row, response, item in zip(valid_rows, responses, encode_inputs):
            payload, record = _prediction(row, response, item["camera_intrinsic"], name_to_id,
                                          args.prediction_mode)
            record["image"] = relative(item["images"][0], args.output_dir)
            record["depths"] = [relative(d, args.output_dir) for d in item["depths"]]
            payloads.append(payload)
            records.append(record)

    subset = args.max_rows is not None or args.sample_fraction is not None

    _write_jsonl(partial_dir / f"predictions.rank{rank}.jsonl", payloads)
    _write_jsonl(partial_dir / f"requests_responses.rank{rank}.jsonl", records)
    _finish_rank(partial_dir, rank)
    if rank == 0:
        _wait_for_ranks(partial_dir, world)
        # Every row leaves exactly one record, with or without a prediction.
        merged_records = _read_shards(partial_dir, "requests_responses", world, expected=len(rows))
        merged_payloads = _read_shards(partial_dir, "predictions", world)
        keys = [(p["dataset_name"], p["image_id"]) for p in merged_payloads]
        if len(set(keys)) != len(keys):
            raise RuntimeError("Duplicate image across ranks")
        merged_payloads.sort(key=lambda p: (p["dataset_name"], p["image_id"]))
        args.output_dir.mkdir(parents=True, exist_ok=True)
        _write_jsonl(args.output_dir / "requests_responses.jsonl", merged_records)
        _write_jsonl(args.output_dir / "predictions.jsonl", merged_payloads)
        _write_sample_ids(args.output_dir, [_row_key(row) for row in rows] if subset else None)
        n_parsed = sum(1 for r in merged_records if r.get("predictions"))
        n_ok = sum(1 for p in merged_payloads if p["boxes3d"])
        manifest = {
            "status": "completed",
            "requests_jsonl": relative(args.requests_jsonl, args.output_dir),
            **run_paths(args),
            "task": "box" if args.prompt_style == "box_prompt_with_description" else "description",
            "prompt_style": args.prompt_style,
            "prediction_mode": args.prediction_mode,
            "depth_mode": args.depth_mode,
            "row_count": len(rows),
            "image_count": len(merged_payloads),
            "rows_with_prediction": n_ok,
            "rows_with_parsed_response": n_parsed,
            "parse_success_rate": (n_ok / len(merged_payloads)) if merged_payloads else 0.0,
            "subset": subset,
            "sample_fraction": args.sample_fraction,
            "world_size": world,
            **_input_limits(),
            # Scoring runs in another process; these select the GT it must use.
            "ground_truth": relative(args.ground_truth, args.output_dir),
        }
        (args.output_dir / "run_manifest.json").write_text(
            json.dumps(_jsonable(manifest), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8")


if __name__ == "__main__":
    main()
