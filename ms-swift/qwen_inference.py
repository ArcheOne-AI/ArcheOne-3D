# Copyright (c) ArcheOne-3D Authors. Apache-2.0.
"""Model loading and input assembly for ArcheOne-3D inference.

This module is the inference-side companion to the training code. The evaluation
runner (``eval/integrations/archeone_eval/backend.py``) imports it by path
and uses two entry points:

``load_model_and_template``
    Load a full fine-tuned or LoRA checkpoint and build the ``qwen3_5`` template.
``build_encode_input``
    Turn one evaluation sample into the dict the template expects: messages,
    media paths, camera intrinsics, bbox/point prompt coordinates and depth paths.

Metrics are *not* computed here. After generation, the benchmark scorers evaluate the
predictions (``eval/scripts/compute_eval_metrics.py``
and the vis4d config callbacks).
"""
from __future__ import annotations

import json
import os
from copy import deepcopy
from typing import Any, Dict, Optional

import torch
import torch.distributed as dist

from swift import get_model_processor, get_template
from swift.tuners import Swift

# Relative media paths in a sample resolve against these two roots.
ROOT_IMAGE_DIR = os.environ.get("ROOT_IMAGE_DIR", os.environ.get("ARCHEONE_DATA_ROOT", ""))
ROOT_DEPTH_DIR = os.environ.get("ROOT_DEPTH_DIR", ROOT_IMAGE_DIR)


def _get_dist_info() -> tuple[int, int]:
    """Return the initialized distributed rank/world size, or single-process defaults."""
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def _load_remapped_weights(model, checkpoint_path: str) -> None:
    """Copy ``model.language_model.visual.*`` weights onto ``model.visual.*``.

    Older checkpoints stored the vision tower under the language model. Loading
    them as-is leaves the vision tower randomly initialised, so the shards are
    read directly and the tensors are copied onto the current parameter names.
    """
    from safetensors import safe_open

    index_path = os.path.join(checkpoint_path, "model.safetensors.index.json")
    if not os.path.exists(index_path):
        print("[eval] No safetensors index found, skipping remap")
        return

    with open(index_path) as f:
        index = json.load(f)

    weight_map = index.get("weight_map", {})
    keys_to_remap = {k: v for k, v in weight_map.items()
                     if k.startswith("model.language_model.visual.")}
    if not keys_to_remap:
        print("[eval] No keys need remapping")
        return

    shard_to_keys: dict[str, list[str]] = {}
    for key, shard in keys_to_remap.items():
        shard_to_keys.setdefault(shard, []).append(key)

    remapped = 0
    for shard, keys in shard_to_keys.items():
        shard_path = os.path.join(checkpoint_path, shard)
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            for old_key in keys:
                new_key = old_key.replace("model.language_model.visual.", "model.visual.", 1)
                tensor = f.get_tensor(old_key)
                parts = new_key.split(".")
                obj = model
                for part in parts[:-1]:
                    obj = getattr(obj, part)
                param = getattr(obj, parts[-1])
                with torch.no_grad():
                    param.copy_(tensor.to(param.dtype))
                remapped += 1

    print(f"[eval] Remapped and loaded {remapped} weight keys: "
          f"model.language_model.visual.* -> model.visual.*")


def _load_lingbot_encoder_weights(model, checkpoint_path: str) -> None:
    """Copy ``model.visual.lingbot_depth_encoder.*`` into the depth encoder.

    The encoder is registered after ``from_pretrained`` (``build_lingbot_depth_encoder``
    runs lazily from the pretrained ``model.pt``), so ``from_pretrained`` reports its
    checkpoint tensors as UNEXPECTED and drops them. Read those tensors from the
    shards and copy them onto the encoder the model will actually use.
    """
    visual = getattr(model, "visual", None)
    if visual is None or not hasattr(visual, "build_lingbot_depth_encoder"):
        print("[eval] No lingbot depth encoder on this model, skipping")
        return

    index_path = os.path.join(checkpoint_path, "model.safetensors.index.json")
    if not os.path.exists(index_path):
        print("[eval] No safetensors index found, skipping depth encoder load")
        return
    with open(index_path) as f:
        weight_map = json.load(f).get("weight_map", {})
    prefix = "model.visual.lingbot_depth_encoder."
    keys = {k: v for k, v in weight_map.items() if k.startswith(prefix)}
    if not keys:
        print("[eval] No depth encoder weights in checkpoint")
        return

    model_dtype = next(model.parameters()).dtype
    encoder = visual.build_lingbot_depth_encoder(model_dtype=model_dtype)

    from safetensors import safe_open

    shard_to_keys: dict[str, list[str]] = {}
    for key, shard in keys.items():
        shard_to_keys.setdefault(shard, []).append(key)
    state = {}
    for shard, shard_keys in shard_to_keys.items():
        with safe_open(os.path.join(checkpoint_path, shard), framework="pt", device="cpu") as f:
            for key in shard_keys:
                state[key[len(prefix):]] = f.get_tensor(key)
    missing, unexpected = encoder.load_state_dict(state, strict=False)
    print(f"[eval] Loaded {len(state)} depth-encoder tensors into lingbot_depth_encoder "
          f"(missing={len(missing)}, unexpected={len(unexpected)})")
    if missing or unexpected:
        print(f"[eval]   missing[:5]={list(missing)[:5]} unexpected[:5]={list(unexpected)[:5]}")


def load_model_and_template(
    checkpoint_path: str,
    base_model: Optional[str] = None,
    torch_dtype=torch.bfloat16,
    use_thinking: bool = False,
    remap_visual: bool = True,
    full_model: bool = False,
):
    """Load an ArcheOne-3D checkpoint and return ``(model, template)``.

    Args:
        checkpoint_path: a full fine-tuned model directory, or a LoRA adapter directory.
        base_model: base checkpoint for adapter loading; defaults to ``QWEN_BASE_MODEL``
            or the release's ``models/qwen3.5-4b`` directory.
        use_thinking: keep the model's thinking prefix instead of the non-thinking one
            used during training.
        remap_visual: remap ``model.language_model.visual.*`` keys (see
            :func:`_load_remapped_weights`).
        full_model: treat the checkpoint as a complete model even without ``args.json``.
    """
    # Enable TF32 for matmul and convolution on Ampere and newer GPUs.
    if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    adapter_config = os.path.join(checkpoint_path, "adapter_config.json")
    tuner_type = "lora" if os.path.isfile(adapter_config) else "full"
    args_path = os.path.join(checkpoint_path, "args.json")
    if full_model:
        tuner_type = "full"
    elif os.path.isfile(args_path):
        with open(args_path, encoding="utf-8") as f:
            tuner_type = json.load(f).get("tuner_type", tuner_type)
    if tuner_type != "full" and base_model is None:
        local_base = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                  "models", "qwen3.5-4b")
        base_model = os.environ.get("QWEN_BASE_MODEL", local_base)

    # One GPU per rank when distributed, otherwise pin everything to cuda:0.
    # device_map="auto" can split parameters between CPU and GPU, which breaks the
    # depth-slot path: tensors built on hidden_states.device then collide with
    # CPU-resident weights and generation returns nothing.
    rank, world_size = _get_dist_info()
    if world_size > 1:
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        device_map = f"cuda:{local_rank}"
        print(f"[eval][rank {rank}] Loading model on {device_map}")
    elif torch.cuda.is_available():
        device_map = "cuda:0"
        print(f"[eval] Single-GPU mode: loading model on {device_map}")
    else:
        device_map = "auto"

    if tuner_type == "full":
        print(f"[eval] Loading full fine-tuned model from: {checkpoint_path}")
        model, processor = get_model_processor(
            checkpoint_path, torch_dtype=torch_dtype, device_map=device_map)
        if remap_visual:
            _load_remapped_weights(model, checkpoint_path)
        _load_lingbot_encoder_weights(model, checkpoint_path)
        model.eval()
    else:
        print(f"[eval] Loading base model: {base_model}")
        print(f"[eval] Loading adapter: {checkpoint_path}")
        model, processor = get_model_processor(
            base_model, torch_dtype=torch_dtype, device_map=device_map)
        model = Swift.from_pretrained(model, checkpoint_path)
        model.eval()

    template = get_template(processor, template_type="qwen3_5")
    template.model = model
    template.set_mode("transformers")
    if not use_thinking:
        # Training used --add_non_thinking_prefix true; match it so the model
        # emits JSON directly instead of an empty reasoning block.
        template.response_prefix = "<think>\n\n</think>\n\n"
    return model, template


def build_encode_input(sample: Dict[str, Any]) -> Dict[str, Any]:
    """Assemble one evaluation sample into the dict the template expects.

    Assistant turns are dropped, relative media paths are resolved against
    ``ROOT_IMAGE_DIR``/``ROOT_DEPTH_DIR``, ``<depth>`` tags decide how many depth
    maps to attach, and ``<bbox>``/``<point>`` tags become the placeholder tokens
    that the SAM2 prompt encoder later fills.
    """
    def media_path(path, root):
        if not isinstance(path, (str, os.PathLike)):
            return path
        # Runners supply paths relative to their working directory. Dataset rows
        # may instead use a path relative to the configured media root.
        path = os.path.expanduser(path)
        return os.path.relpath(path if os.path.isfile(path) else os.path.join(root, path))

    messages = deepcopy(sample["messages"])
    messages = [m for m in messages if m["role"] != "assistant"]

    images = [
        media_path(p, ROOT_IMAGE_DIR)
        for p in sample.get("images", [])
    ]

    meta = sample.get("meta_info", {})
    depth_paths = meta.get("depth_paths", [])
    depth_tag_count = sum(m.get("content", "").count("<depth>")
                          for m in messages if isinstance(m.get("content"), str))
    if depth_paths and depth_tag_count > 0:
        depths = [
            media_path(p, ROOT_DEPTH_DIR)
            for p in depth_paths[:depth_tag_count]
        ]
    else:
        depths = []
    camera_intrinsic = meta.get("camera_intrinsic", None)

    # bbox/point prompts, matching the training preprocessor's field names.
    input_bbox_2d = meta.get("input_bbox_2d") or meta.get("bbox_xyxy")
    input_point_2d = meta.get("input_point_2d") or meta.get("point_xy_pixel")

    # <bbox>/<point> become the placeholder tokens the prompt encoder replaces.
    if input_bbox_2d is not None:
        for msg in messages:
            if msg.get("role") == "user" and "<bbox>" in msg.get("content", ""):
                msg["content"] = msg["content"].replace("<bbox>", "<|box_start|>")
    if input_point_2d is not None:
        for msg in messages:
            if msg.get("role") == "user" and "<point>" in msg.get("content", ""):
                msg["content"] = msg["content"].replace("<point>", "<|object_ref_start|>")

    return {
        "messages": messages,
        "images": images,
        "depths": depths,
        "camera_intrinsic": camera_intrinsic,
        "input_bbox_2d": input_bbox_2d,
        "input_point_2d": input_point_2d,
    }


__all__ = ["load_model_and_template", "build_encode_input", "ROOT_IMAGE_DIR", "ROOT_DEPTH_DIR"]
