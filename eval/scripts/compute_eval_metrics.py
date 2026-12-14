#!/usr/bin/env python3
"""Score a finished evaluation from its run directory.

The runners only write predictions.  This script rebuilds the evaluator
callbacks from the config and GT recorded in the run's ``run_manifest.json`` and
scores ``predictions.jsonl``, without touching the model.

Usage::

    python scripts/compute_eval_metrics.py --run-dir <task-output>

A subset run is scored on the GT of the images it evaluated (``sample_ids.json``),
so skipped images do not count as misses.  The scores are written to the run
directory as ``metrics.json``.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True,
                   help="directory holding the runner's predictions.jsonl and run_manifest.json")
    p.add_argument("--config", help="overrides the eval config recorded in the manifest")
    p.add_argument("--output", type=Path, help="defaults to <run dir>/metrics.json")
    p.add_argument("--exclude-image-path", action="append", default=[], metavar="SUBSTRING",
                   help="drop GT images whose file_path contains SUBSTRING, and their "
                        "predictions; repeatable")
    return p.parse_args(argv)


def _load_predictions(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            # The runner json-dumps tensors to lists and image ids as strings.
            row["image_id"] = int(row["image_id"])
            rows.append(row)
    return rows


def _keep_images(coco, image_ids: set[int]) -> None:
    coco.dataset["images"] = [i for i in coco.dataset["images"] if i["id"] in image_ids]
    coco.dataset["annotations"] = [a for a in coco.dataset["annotations"] if a["image_id"] in image_ids]
    with contextlib.redirect_stdout(io.StringIO()):
        coco.createIndex()


def _restrict_gt(evaluator, sample_ids: dict[str, list[int]]) -> None:
    """Limit an evaluator's GT to the images of a subset run."""
    if hasattr(evaluator, "evaluators"):  # Omni3DEvaluator: one evaluator per dataset
        evaluator.overall_imgIds = set()
        for name, child in evaluator.evaluators.items():
            _keep_images(child._coco_gt, {int(i) for i in sample_ids.get(name, [])})
            evaluator.overall_imgIds.update(child._coco_gt.getImgIds())
    else:
        _keep_images(evaluator._coco_gt, {int(i) for ids in sample_ids.values() for i in ids})


def _matches(img: dict[str, Any], substrings: list[str]) -> bool:
    path = str(img.get("file_path", ""))
    return any(s in path for s in substrings)


def _exclude_images(evaluator, substrings: list[str]) -> set[int]:
    """Drop GT images whose file_path matches, returning the removed image ids."""
    if not substrings:
        return set()
    dropped: set[int] = set()
    if hasattr(evaluator, "evaluators"):  # Omni3DEvaluator: one evaluator per dataset
        evaluator.overall_imgIds = set()
        for child in evaluator.evaluators.values():
            images = child._coco_gt.dataset["images"]
            keep = {int(i["id"]) for i in images if not _matches(i, substrings)}
            dropped |= {int(i["id"]) for i in images} - keep
            _keep_images(child._coco_gt, keep)
            evaluator.overall_imgIds.update(child._coco_gt.getImgIds())
    else:
        images = evaluator._coco_gt.dataset["images"]
        keep = {int(i["id"]) for i in images if not _matches(i, substrings)}
        dropped = {int(i["id"]) for i in images} - keep
        _keep_images(evaluator._coco_gt, keep)
    return dropped


def _to_det3d_out(row: dict[str, Any]):
    """Rebuild the container the eval connector expects."""
    from grounding_eval.data_types import Det3DOut

    def tensor(values, width=None, dtype=torch.float32):
        values = torch.tensor(values, dtype=dtype)
        return [values.reshape(-1, width) if width else values.reshape(-1)]

    return Det3DOut(
        boxes=tensor(row["boxes"], 4),
        boxes3d=tensor(row["boxes3d"], 10),
        scores=tensor(row["scores"]),
        class_ids=tensor(row["class_ids"], dtype=torch.long),
        depth_maps=None,
    )


def main(argv=None) -> int:
    args = parse_args(argv)
    sys.path.insert(0, str(REPO_ROOT))

    from integrations.archeone_eval.paths import config_file, manifest_path, relative
    from integrations.archeone_eval.run import (
        _EvalData,
        _jsonable,
        _load_config,
        _make_evaluators,
    )

    manifest = json.loads((args.run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    config_name = args.config or manifest_path(args.run_dir, manifest, "config")
    gt_path = None
    if manifest.get("ground_truth"):
        gt_path = manifest_path(args.run_dir, manifest, "ground_truth")
        os.environ["ARCHEONE_EVAL_GROUND_TRUTH"] = gt_path
    predictions_path = args.run_dir / "predictions.jsonl"
    predictions = _load_predictions(predictions_path)
    if not predictions:
        print(f"[error] no predictions in {predictions_path}", file=sys.stderr)
        return 1

    config = _load_config(config_name)
    with contextlib.redirect_stdout(io.StringIO()):
        evaluators = _make_evaluators(config)

    sample_path = args.run_dir / "sample_ids.json"
    if manifest.get("subset") and sample_path.is_file():
        sample_ids = json.loads(sample_path.read_text(encoding="utf-8"))
        for entry in evaluators:
            _restrict_gt(entry["evaluator"], sample_ids)

    excluded: set[int] = set()
    if args.exclude_image_path:
        for entry in evaluators:
            excluded |= _exclude_images(entry["evaluator"], args.exclude_image_path)
        kept = [row for row in predictions if row["image_id"] not in excluded]
        print(f"[metrics] excluding {len(predictions) - len(kept)} of {len(predictions)} "
              f"predictions by image path: {args.exclude_image_path}")
        predictions = kept
        if not predictions:
            print("[error] every prediction was excluded", file=sys.stderr)
            return 1

    for row in predictions:
        prediction = _to_det3d_out(row)
        data = _EvalData(
            sample_names=[row["image_id"]],
            dataset_name=[row.get("dataset_name", "")],
        )
        for entry in evaluators:
            entry["evaluator"].process_batch(**entry["connector"](prediction, data))

    output = args.output or (args.run_dir / "metrics.json")
    results: dict[str, Any] = {}
    for entry in evaluators:
        evaluator = entry["evaluator"]
        evaluator.gather(lambda items: None)  # single-process: nothing to merge
        evaluator.process()
        for metric in entry["metrics"]:
            metric_dict, report = evaluator.evaluate(metric)
            key = f"{entry['prefix']}/{metric}"
            results[key] = {"metrics": _jsonable(metric_dict), "report": report}
            with contextlib.suppress(Exception):
                evaluator.save(metric, str(args.run_dir / entry["prefix"] / metric))

    config_path = config_file(config_name)
    payload = {
        "path_base": "metrics file directory",
        "run_dir": relative(args.run_dir, output.parent),
        "config": relative(config_path, output.parent) if config_path else config_name,
        "ground_truth": relative(gt_path, output.parent) if gt_path else None,
        "image_count": len(predictions),
        "sample_fraction": manifest.get("sample_fraction"),
        "excluded_image_path": args.exclude_image_path,
        "evaluations": results,
    }
    tmp = output.with_name(f".{output.name}.tmp")
    tmp.write_text(json.dumps(_jsonable(payload), indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    os.replace(tmp, output)

    print(f"[metrics] scored {len(predictions)} images with {config_name}")
    for key, value in results.items():
        flat = {k: v for k, v in value["metrics"].items()
                if isinstance(v, (int, float))}
        headline = {k: round(v, 4) for k, v in flat.items()
                    if k in ("AP", "AP15", "AP25", "AP50", "ODS_Canonical", "APRel3D")}
        print(f"  {key}: {headline or flat}")
    print(f"[write] {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
