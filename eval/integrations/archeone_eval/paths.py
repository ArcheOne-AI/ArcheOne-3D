"""Path conventions for model inputs and portable evaluation artifacts."""
import os
from pathlib import Path

EVAL_ROOT = Path(__file__).resolve().parents[2]
RUN_BASE = "run directory"


def relative(path, base="."):
    return os.path.relpath(path, base)


def config_file(name):
    if not name.endswith((".py", ".yaml")):
        return None  # registered vis4d config name
    path = Path(name)
    return path if path.is_absolute() or path.is_file() else EVAL_ROOT / path


def run_paths(args):
    config = config_file(args.config)
    return {"path_base": RUN_BASE,
            "config": relative(config, args.output_dir) if config else args.config,
            "checkpoint": relative(args.checkpoint, args.output_dir),
            "inference_py": relative(args.inference_py, args.output_dir)}


def manifest_path(run_dir, manifest, key):
    value = manifest[key]
    if key == "config" and not value.endswith((".py", ".yaml")):
        return value
    if "path_base" in manifest:
        if manifest["path_base"] != RUN_BASE:
            raise ValueError(f"Unsupported manifest path_base: {manifest['path_base']!r}")
        return relative(run_dir / value)
    # Legacy manifests used absolute GT/request paths and eval-relative configs.
    return str(config_file(value)) if key == "config" else value
