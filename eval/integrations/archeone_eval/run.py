"""Config-driven, 3-D-only model evaluation on the grounding benchmarks.

Mirrors ``vis4d test --config <config>``: the config's test dataset supplies
the annotation parsing and ignore handling.  This module only runs inference;
``scripts/compute_eval_metrics.py`` scores the predictions with the config's
evaluator callbacks.  Only the model is replaced; the
reference image preprocessing (resize/normalize/pad/collate) is bypassed:
each request carries the original image path, original intrinsics and the
retained GT boxes in original pixels.  2D metrics are never evaluated.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import random
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from .paths import config_file, relative, run_paths

ORACLE_COLLATORS = {"oracle_collate_fn"}
TEXT_COLLATORS = {"text_collate_fn"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, help="eval config, e.g. configs/in_the_wild/text_with_depth.py")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--inference-py", required=True)
    p.add_argument("--task", choices=("box", "point", "label"), required=True)
    p.add_argument("--depth-mode", choices=("with_depth", "wo_depth"),
                   help="Defaults to the config: with_depth when its datasets load depth")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=4, help="Prompt microbatch size")
    p.add_argument("--max-images", type=int, help="Smoke-test subset")
    p.add_argument("--max-images-per-dataset", type=int,
                   help="Smoke-test subset taking the first N images of every config dataset")
    p.add_argument("--sample-fraction", type=float,
                   help="Evaluate this fraction of every dataset; scoring uses the same images' GT")
    p.add_argument("--local-rank", type=int, default=int(os.environ.get("LOCAL_RANK", 0)))
    p.add_argument("--resume", action="store_true",
                   help="Skip images already recorded under <output-dir>/partial by an interrupted run")
    return p.parse_args(argv)


def _distributed(local_rank: int):
    if not dist.is_initialized() and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if backend == "nccl":
            torch.cuda.set_device(local_rank)
        # Building the dataset mapping can take minutes on network storage; the
        # 10-minute default then times the group out while the slowest rank is
        # still scanning annotations. ARCHEONE_DIST_TIMEOUT_SECONDS overrides it.
        dist.init_process_group(
            backend=backend,
            timeout=timedelta(seconds=int(os.environ.get("ARCHEONE_DIST_TIMEOUT_SECONDS", "3600"))),
        )
    if dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def _load_config(path: str):
    from vis4d.config.registry import get_config_by_name

    with contextlib.redirect_stdout(io.StringIO()):
        return get_config_by_name(str(config_file(path) or path))


def _collator_name(config) -> str:
    collate = config.data.test_dataloader.init_args.collate_fn
    path = collate.init_args.instantiable["_class_path"] if "init_args" in collate else collate.class_path
    return str(path).rsplit(".", 1)[-1]


def _check_task(config, task: str) -> str:
    """box/point need an oracle config, label a text config, as in vis4d."""
    name = _collator_name(config)
    if task in {"box", "point"} and name not in ORACLE_COLLATORS:
        raise ValueError(f"--task {task} needs an oracle (box prompt) config; got collator {name}")
    if task == "label" and name not in TEXT_COLLATORS:
        raise ValueError(f"--task label needs a text-prompt config; got collator {name}")
    return name


def _leaf_datasets(pipe) -> list:
    children = getattr(pipe, "datasets", None)
    if children is None:
        return [pipe]
    return [leaf for child in children for leaf in _leaf_datasets(child)]


def _make_datasets(config) -> list:
    from vis4d.config.config_dict import instantiate_classes

    pipe = instantiate_classes(config.data.test_dataloader.init_args.datasets)
    datasets = _leaf_datasets(pipe)
    if not all(hasattr(d, "samples") and hasattr(d, "categories") for d in datasets):
        raise TypeError("Config test datasets must be COCO3D datasets")
    return datasets


def _make_evaluators(config) -> list[dict[str, Any]]:
    """Instantiate the config's evaluator callbacks, dropping 2D metrics."""
    from vis4d.config.config_dict import instantiate_classes

    evaluators = []
    for callback in config.callbacks:
        if not str(callback.class_path).endswith("EvaluatorCallback"):
            continue
        args = callback.init_args
        evaluator = instantiate_classes(args.evaluator)
        metrics = list(args.get("metrics_to_eval") or evaluator.metrics)
        metrics = [m for m in metrics if m != "2D"]
        if not metrics:
            continue
        evaluators.append({
            "evaluator": evaluator,
            "connector": instantiate_classes(args.test_connector),
            "metrics": metrics,
            "prefix": args.get("save_prefix") or f"evaluator_{len(evaluators)}",
        })
    if not evaluators:
        raise ValueError("Config defines no evaluator with 3D metrics")
    return evaluators


class _EvalData(dict):
    """Dict that also allows attribute access, like GroundingInput."""

    __getattr__ = dict.__getitem__


def _image_input(dataset, sample, cache_dir: Path) -> str:
    """Original image as a path for ms-swift; decode only for packed backends."""
    path = dataset._resolve_data_path(sample["img"]["file_path"])
    if os.path.isfile(path):
        return relative(path)
    from PIL import Image

    target = cache_dir / dataset.dataset_name / f"{sample['img_id']}.png"
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.stem}.{os.getpid()}.png")
        with Image.open(io.BytesIO(dataset.data_backend.get(path))) as image:
            image.convert("RGB").save(tmp)
        os.replace(tmp, target)
    return relative(target)


def _depth_input(dataset, sample, cache_dir: Path) -> str:
    """Depth file in ms-swift's training format (.npz, millimetres).

    InTheWild depth is already such an .npz.  Other datasets store depth in
    their own encodings, so decode it with the dataset's loader (metres) and
    cache it as a millimetre .npz.
    """
    if "depth_filename" not in sample:
        raise FileNotFoundError(f"No depth file for {dataset.dataset_name} image_id={sample['img_id']}")
    path = dataset._resolve_data_path(sample["depth_filename"])
    if path.endswith(".npz") and os.path.isfile(path):
        return relative(path)
    target = cache_dir / dataset.dataset_name / f"{sample['img_id']}.npz"
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        depth_m = dataset.get_depth_map(sample)
        np.savez_compressed(target, depth=(depth_m * 1000.0).astype(np.float32))
    return relative(target)


def _jsonable(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _write_jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(_jsonable(row), ensure_ascii=False) + "\n")


def _append_jsonl(handle, rows):
    """Append rows and flush, so a killed run keeps every finished sample."""
    for row in rows:
        handle.write(json.dumps(_jsonable(row), ensure_ascii=False) + "\n")
    handle.flush()


def _read_jsonl_lenient(path: Path):
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:  # last line cut off by a killed run
                pass
    return rows


def _key(row):
    return (row["dataset_name"], row["image_id"])


def _finish_rank(partial_dir: Path, rank: int) -> None:
    """Mark this rank's shards complete; call only after closing them."""
    (partial_dir / f"done.rank{rank}").touch()


def _wait_for_ranks(partial_dir: Path, world: int, poll: float = 5.0) -> None:
    """Rank 0: wait on files, as ranks can finish far apart and a collective would time out.

    A rank that dies never reports, but torchrun or the eval launcher stops this one.
    """
    while not all((partial_dir / f"done.rank{rank}").exists() for rank in range(world)):
        time.sleep(poll)


def _read_shards(partial_dir: Path, name: str, world: int, keep=None, expected: int | None = None,
                 attempts: int = 12, delay: float = 5.0) -> list:
    """Read every rank's shard; shared storage can show a finished file late."""
    for attempt in range(1, attempts + 1):
        rows = [row for rank in range(world)
                for row in _read_jsonl_lenient(partial_dir / f"{name}.rank{rank}.jsonl")
                if keep is None or keep(row)]
        if expected is None or len(rows) == expected:
            return rows
        if attempt < attempts:
            time.sleep(delay)
    raise RuntimeError(f"Read {len(rows)} rows of {name} shards in {partial_dir}, expected {expected}")


def _prepare_partial(partial_dir: Path, meta: dict, resume: bool):
    """Rank 0: reset partial/, or fold its finished samples into the rank-0 shards.

    A sample counts as finished once its prediction line exists.  Its records
    are appended before that line, so records of an interrupted sample are
    dropped, and records are only taken from the shard that holds the kept
    prediction.  Returns the finished payloads and records.
    """
    partial_dir.mkdir(parents=True, exist_ok=True)
    meta_path = partial_dir / "meta.json"
    payloads, records = [], []
    if resume and meta_path.is_file():
        previous = json.loads(meta_path.read_text(encoding="utf-8"))
        if previous != meta:
            raise ValueError(f"--resume settings differ from {meta_path}:\n  old {previous}\n  new {meta}")
        source = {}
        for path in sorted(partial_dir.glob("predictions.rank*.jsonl")):
            shard = path.name.replace("predictions", "requests_responses", 1)
            for row in _read_jsonl_lenient(path):
                if _key(row) not in source:
                    source[_key(row)] = shard
                    payloads.append(row)
        for path in sorted(partial_dir.glob("requests_responses.rank*.jsonl")):
            records.extend(r for r in _read_jsonl_lenient(path) if source.get(_key(r)) == path.name)
    elif resume:
        print(f"[eval] --resume: no {meta_path}, starting from scratch", flush=True)
    stale = [p for p in partial_dir.glob("*.rank*.jsonl") if not p.name.endswith(".rank0.jsonl")]
    stale += partial_dir.glob("done.rank*")
    for name, rows in (("predictions.rank0.jsonl", payloads), ("requests_responses.rank0.jsonl", records)):
        tmp = partial_dir / f"{name}.tmp"
        _write_jsonl(tmp, rows)
        os.replace(tmp, partial_dir / name)
    for path in stale:
        path.unlink()
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payloads, records


def _input_limits() -> dict[str, str]:
    """Limits that change predictions, when set; recorded with the results."""
    names = {"image_max_token_num": "IMAGE_MAX_TOKEN_NUM", "image_min_token_num": "IMAGE_MIN_TOKEN_NUM",
             "max_length": "ARCHEONE_MAX_LENGTH"}
    return {key: os.environ[name] for key, name in names.items() if os.environ.get(name)}


def _sample_keys(keys, fraction: float) -> set:
    """Fixed choice of (dataset, image id) keys per dataset.

    Depends only on the keys, so every model and depth mode gets the same images.
    """
    if not 0 < fraction <= 1:
        raise ValueError("--sample-fraction must be in (0, 1]")
    chosen = set()
    for dataset_name in {key[0] for key in keys}:
        group = sorted((key for key in keys if key[0] == dataset_name),
                       key=lambda key: hashlib.sha256(f"{key[0]}:{key[1]}".encode()).hexdigest())
        chosen.update(group[:math.ceil(len(group) * fraction)])
    return chosen


def _write_sample_ids(output_dir: Path, keys) -> None:
    """Record a subset run's images, or clear those of an earlier run with keys=None."""
    path = output_dir / "sample_ids.json"
    if keys is None:
        path.unlink(missing_ok=True)
        return
    ids: dict[str, list] = {}
    for dataset_name, image_id in keys:
        ids.setdefault(dataset_name, []).append(image_id)
    path.write_text(json.dumps(_jsonable(ids)) + "\n", encoding="utf-8")


def main(argv=None):
    args = parse_args(argv)
    if args.batch_size < 1 or args.max_new_tokens < 1:
        raise ValueError("--batch-size and --max-new-tokens must be positive")
    if args.max_images is not None and args.max_images < 1:
        raise ValueError("--max-images must be positive")
    rank, world = _distributed(args.local_rank)

    config = _load_config(args.config)
    collator = _check_task(config, args.task)
    datasets = _make_datasets(config)
    config_depth = any("depth_maps" in d.keys_to_load for d in datasets)
    depth_mode = args.depth_mode or ("with_depth" if config_depth else "wo_depth")

    order = [(d, i) for d in datasets for i in range(len(d.samples))]
    if args.max_images_per_dataset is not None:
        order = [(d, i) for d in datasets for i in range(min(len(d.samples), args.max_images_per_dataset))]
    selected = order if args.max_images is None else order[:args.max_images]
    if args.sample_fraction is not None:
        chosen = _sample_keys([(d.dataset_name, d.samples[i]["img_id"]) for d, i in selected],
                              args.sample_fraction)
        selected = [(d, i) for d, i in selected if (d.dataset_name, d.samples[i]["img_id"]) in chosen]

    # Settings that change predictions; --resume refuses partial/ written with others.
    paths = run_paths(args)
    meta = {**paths, "task": args.task, "depth_mode": depth_mode,
            "max_new_tokens": args.max_new_tokens, **_input_limits()}
    partial_dir = args.output_dir / "partial"
    payloads, records = [], []
    if rank == 0:
        payloads, records = _prepare_partial(partial_dir, meta, args.resume)
    done = {_key(p) for p in payloads}
    if dist.is_initialized():
        # Also keeps other ranks from touching partial/ before rank 0 has reset it.
        box = [done]
        dist.broadcast_object_list(box, src=0)
        done = box[0]
    wanted = {(d.dataset_name, d.samples[i]["img_id"]) for d, i in selected}
    resumed = len(wanted & done)
    pending = [(d, i) for d, i in selected if (d.dataset_name, d.samples[i]["img_id"]) not in done]
    if rank == 0 and args.resume:
        print(f"[eval] resume: {resumed} done, {len(pending)} pending", flush=True)
    local = pending[rank::world]

    from .adapter import ModelAdapter
    from .backend import ModelBackend

    # Every rank loads its own backend; no detector model is loaded.
    backend = ModelBackend(args.checkpoint, inference_py_path=args.inference_py,
                          max_new_tokens=args.max_new_tokens)
    adapter = ModelAdapter(backend, task=args.task, depth_mode=depth_mode,
                          microbatch_size=args.batch_size)
    cache_dir = args.output_dir / "depth_cache"
    # Per-rank live records, appended after every sample; merged on rank 0 below.
    # Records go first: a prediction line marks its sample as finished.
    with (partial_dir / f"predictions.rank{rank}.jsonl").open("a", encoding="utf-8") as pred_file, \
            (partial_dir / f"requests_responses.rank{rank}.jsonl").open("a", encoding="utf-8") as record_file:
        for dataset, index in local:
            sample = dataset.samples[index]
            image_id = sample["img_id"]
            depth = _depth_input(dataset, sample, cache_dir) if depth_mode == "with_depth" else None
            prediction = adapter(
                sample, image_path=_image_input(dataset, sample, args.output_dir / "image_cache"),
                categories=dataset.categories, depth_path=depth,
                rng=random.Random(f"{dataset.dataset_name}:{image_id}"),
            )
            payload = {
                "dataset_name": dataset.dataset_name, "image_id": image_id,
                "boxes": _jsonable(prediction.boxes[0]), "boxes3d": _jsonable(prediction.boxes3d[0]),
                "scores": _jsonable(prediction.scores[0]), "class_ids": _jsonable(prediction.class_ids[0]),
            }
            sample_records = [dict(record, dataset_name=dataset.dataset_name,
                                   image=relative(record["image"], args.output_dir),
                                   depths=[relative(d, args.output_dir) for d in record["depths"]])
                              for record in adapter.last_records]
            _append_jsonl(record_file, sample_records)
            _append_jsonl(pred_file, [payload])

    subset = (args.max_images is not None or args.max_images_per_dataset is not None
              or args.sample_fraction is not None)
    _finish_rank(partial_dir, rank)
    if rank == 0:
        _wait_for_ranks(partial_dir, world)
        in_selection = lambda row: _key(row) in wanted
        merged_payloads = _read_shards(partial_dir, "predictions", world, in_selection, len(selected))
        merged_records = _read_shards(partial_dir, "requests_responses", world, in_selection)
        keys = [(p["dataset_name"], p["image_id"]) for p in merged_payloads]
        if len(set(keys)) != len(keys):
            raise RuntimeError("Duplicate image across ranks")
        merged_payloads.sort(key=lambda p: (p["dataset_name"], p["image_id"]))
        args.output_dir.mkdir(parents=True, exist_ok=True)
        _write_jsonl(args.output_dir / "requests_responses.jsonl", merged_records)
        _write_jsonl(args.output_dir / "predictions.jsonl", merged_payloads)
        _write_sample_ids(args.output_dir, [(d.dataset_name, d.samples[i]["img_id"]) for d, i in selected]
                          if subset else None)
        manifest = {
            "status": "completed", **paths, "test_collator": collator,
            "task": args.task, "depth_mode": depth_mode, "config_loads_depth": config_depth,
            "datasets": {d.dataset_name: len(d.samples) for d in datasets},
            "selected_image_count": len(selected), "image_count": len(merged_payloads),
            "prompt_count": len(merged_records), "subset": subset, "sample_fraction": args.sample_fraction, "world_size": world,
            **_input_limits(),
            "resumed_image_count": resumed,
        }
        (args.output_dir / "run_manifest.json").write_text(
            json.dumps(_jsonable(manifest), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
