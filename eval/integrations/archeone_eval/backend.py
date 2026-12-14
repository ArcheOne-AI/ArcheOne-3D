"""Minimal ms-swift backend for isolated inference requests.

Model loading is shared with ``qwen_inference.py``; evaluation,
GT construction, visualisation and metric code are intentionally not imported.
"""
from __future__ import annotations

from copy import deepcopy
import importlib.util
import os
from pathlib import Path
from types import ModuleType
from typing import Any, Mapping, Sequence

import torch

def _load_eval_module(path: str | os.PathLike[str]) -> ModuleType:
    """Import the explicitly selected inference module after a cheap sanity check."""
    source_path = Path(os.path.relpath(Path(path).expanduser()))
    if not source_path.is_file():
        raise FileNotFoundError(f"qwen_inference.py not found: {source_path}")
    source = source_path.read_text(encoding="utf-8")
    # Importing the module executes it, so never silently import an unrelated file:
    # it has to expose the two entry points this backend consumes.
    required = ("load_model_and_template", "build_encode_input")
    missing = [name for name in required if f"def {name}(" not in source]
    if missing:
        raise ValueError(f"Refusing to import {source_path}: missing {', '.join(missing)}")
    spec = importlib.util.spec_from_file_location("archeone_inference", source_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create import spec for {source_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _to_sample(item: Mapping[str, Any]) -> dict[str, Any]:
    """Build the same sample shape consumed by qwen_inference.build_encode_input."""
    required = {"messages", "images", "depths", "camera_intrinsic", "input_bbox_2d", "input_point_2d"}
    missing = required.difference(item)
    if missing:
        raise KeyError(f"encode_input missing keys: {sorted(missing)}")
    messages = deepcopy(item["messages"])
    messages = [m for m in messages if m["role"] != "assistant"]
    for message in messages:
        if message.get("role") != "user":
            continue
        content = message.get("content", "")
        if not isinstance(content, str):
            raise ValueError("Prompt content must be a string")
        if item["input_bbox_2d"] is not None:
            content = content.replace("<bbox>", "<|box_start|>")
        if item["input_point_2d"] is not None:
            content = content.replace("<point>", "<|object_ref_start|>")
        message["content"] = content
    # qwen_inference.build_encode_input reads these exact fields from meta_info.
    return {
        "messages": messages,
        "images": item["images"],
        "meta_info": {
            "depth_paths": item["depths"],
            "camera_intrinsic": item["camera_intrinsic"],
            "input_bbox_2d": item["input_bbox_2d"],
            "input_point_2d": item["input_point_2d"],
        },
    }


class ModelBackend:
    """Batch generator implementing ``generate(list[encode_input]) -> list[str]``.

    Args are intentionally close to ``qwen_inference.load_model_and_template``.
    ``inference_py_path`` is the module selected in the project environment.
    The module is imported only during construction, not when inputs.py loads.
    """

    def __init__(self, checkpoint_path: str, *, base_model: str | None = None,
                 inference_py_path: str | os.PathLike[str],
                 torch_dtype: torch.dtype = torch.bfloat16,
                 use_thinking: bool = False, remap_visual: bool = True,
                 full_model: bool = True, max_new_tokens: int = 512,
                 temperature: float = 0.0, **loader_kwargs: Any):
        self.inference_py_path = Path(os.path.relpath(Path(inference_py_path).expanduser()))
        self._eval = _load_eval_module(self.inference_py_path)
        loader = getattr(self._eval, "load_model_and_template", None)
        if loader is None:
            raise AttributeError(f"{self.inference_py_path} has no load_model_and_template")
        self.model, self.template = loader(
            checkpoint_path, base_model=base_model, torch_dtype=torch_dtype,
            use_thinking=use_thinking, remap_visual=remap_visual,
            full_model=full_model, **loader_kwargs)
        # Same check as training's --max_length; unset keeps the template's default.
        if os.environ.get("ARCHEONE_MAX_LENGTH"):
            self.template.max_length = int(os.environ["ARCHEONE_MAX_LENGTH"])
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)

    @torch.inference_mode()
    def generate(self, encode_inputs: Sequence[Mapping[str, Any]]) -> list[str]:
        """Generate one decoded response for each encode input, preserving order."""
        if not isinstance(encode_inputs, Sequence):
            raise TypeError("generate expects a sequence of encode_input mappings")
        if not encode_inputs:
            return []
        from swift.template import MaxLengthError

        # Training drops a sample over max_length. Here it gets an empty response,
        # so it scores as a miss and does not end the run.
        responses = [""] * len(encode_inputs)
        encoded, kept = [], []
        for index, item in enumerate(encode_inputs):
            if not isinstance(item, Mapping):
                raise TypeError("each encode_input must be a mapping")
            sample = _to_sample(item)
            builder = getattr(self._eval, "build_encode_input", None)
            encode_input = builder(sample) if builder else sample
            try:
                encoded.append(self.template.encode(encode_input))
            except MaxLengthError as error:
                print(f"[eval] skipped request {item['images']}: {error}", flush=True)
                continue
            kept.append(index)
        if not encoded:
            return responses
        batch = self.template.data_collator(encoded)
        device = next(self.model.parameters()).device
        for key, value in list(batch.items()):
            if isinstance(value, torch.Tensor):
                batch[key] = value.to(device)
        prompt_len = int(batch["input_ids"].shape[1]) if "input_ids" in batch else 0
        _, batch = self.template.pre_forward_hook(self.model, None, batch)
        uses_embeds = "inputs_embeds" in batch and "input_ids" not in batch
        batch.update(max_new_tokens=self.max_new_tokens, do_sample=self.temperature > 0)
        if self.temperature > 0:
            batch["temperature"] = self.temperature
        outputs = self.model.generate(**batch)
        tokenizer = self.template.processor.tokenizer
        for index, output in zip(kept, outputs):
            generated = output if uses_embeds else output[prompt_len:]
            responses[index] = tokenizer.decode(generated, skip_special_tokens=True)
        return responses
