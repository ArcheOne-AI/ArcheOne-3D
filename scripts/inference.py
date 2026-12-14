"""Single-image grounding with WildCamera calibration."""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import mkdtemp

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(os.path.relpath(Path(__file__).absolute().parents[1]))
sys.path[:0] = [str(ROOT / "ms-swift"), str(ROOT / "eval"), os.path.relpath(os.getenv("WILDCAMERA_ROOT", ROOT / "thirdparty/WildCamera"))]
from integrations.archeone_eval.geometry import box9d_to_corners
from integrations.archeone_eval.inputs import task_messages

TASKS = {"box": "2D box prompt", "point": "2D point prompt", "label": "Category label",
         "natural_language": "Natural language"}
TASK_IDS = tuple(TASKS)
EXAMPLES = ROOT / "demo" / "prompts.json"


def parse_prompt(task, value, image_size):
    if task not in ("box", "point"):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("A non-empty text prompt is required.")
        return value.strip(), None
    if isinstance(value, str):
        value = json.loads(value)
    n = 4 if task == "box" else 2
    if not isinstance(value, list) or len(value) != n or any(type(v) not in (float, int) for v in value):
        raise ValueError(f"Expected a JSON array of {n} pixel coordinates for {task}.")
    w, h = image_size
    if not all(0 <= x < w and 0 <= y < h for x, y in zip(value[::2], value[1::2])):
        raise ValueError(f"Coordinates must lie within the {w} x {h} image.")
    if n == 4 and not (value[0] < value[2] and value[1] < value[3]):
        raise ValueError("Box must satisfy x1 < x2 and y1 < y2.")
    return "", value


def calibrate(image, weights):
    import torch

    try:
        from WildCamera.newcrfs.newcrf_incidencefield import NEWCRFIF
    except ModuleNotFoundError as exc:
        if exc.name == "WildCamera":
            raise SystemExit("Set WILDCAMERA_ROOT to the external WildCamera source directory.") from exc
        if exc.name == "mmcv":
            raise SystemExit(
                "WildCamera requires mmcv-lite. Install the project requirements first."
            ) from exc
        raise
    with torch.inference_mode():
        camera = NEWCRFIF(version="large07", pretrained=None)
        camera.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        camera.eval().to("cuda" if torch.cuda.is_available() else "cpu")
        k, _ = camera.inference(image, wtassumption=False)
    if k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0:
        raise ValueError("WildCamera returned invalid camera intrinsics.")
    return k


def check_depth(path, image_size):
    if path.suffix.lower() == ".npy":
        shape = np.load(path, mmap_mode="r", allow_pickle=False).shape
    elif path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as data:
            shape = data["depth" if "depth" in data else data.files[0]].shape
    else:
        with Image.open(path) as depth:
            shape = (depth.height, depth.width) if len(depth.getbands()) == 1 else ()
    if tuple(shape) not in (image_size[::-1], (*image_size[::-1], 1)):
        raise ValueError(
            f"Depth must be a single-channel map aligned to RGB; got {shape}, expected {image_size[::-1]}."
        )


def draw_boxes(image, boxes, k):
    import cv2

    result = image.copy()
    draw = ImageDraw.Draw(result)
    w, h = result.size
    for index, box in enumerate(boxes, 1):
        corners = box9d_to_corners(box["bbox_3d"])
        visible = []
        for i, j in (
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ):
            a, b = corners[[i, j]]
            if max(a[2], b[2]) < 0.01:
                continue
            if a[2] > b[2]:
                a, b = b, a
            if a[2] < 0.01:
                a = a + (b - a) * ((0.01 - a[2]) / (b[2] - a[2]))
            pixels = np.stack((a, b)) @ k.T
            uv = np.clip(np.rint(pixels[:, :2] / pixels[:, 2:]), -1e8, 1e8).astype(int).tolist()
            ok, start, end = cv2.clipLine((0, 0, w, h), *uv)
            if ok:
                draw.line((start, end), fill="black", width=4)
                draw.line((start, end), fill="#257de0", width=2)
                visible.extend((start, end))
        if visible:
            x, y = min(visible, key=lambda xy: (xy[1], xy[0]))
            text = f"{index}: {box['label']}"
            x = max(0, min(x, w - int(draw.textlength(text)) - 3))
            y = max(0, min(y, h - 16))
            draw.rectangle(draw.textbbox((x, y), text), fill="black")
            draw.text((x, y), text, fill="white")
    return result


def render_prediction(image, boxes, k, task, coords, instruction):
    """Render prediction and prompt in separate visual layers, in original RGB pixels."""
    photo = draw_boxes(image, boxes, k)
    draw = ImageDraw.Draw(photo)
    if coords is not None and task in ("point", "box"):
        xy = tuple(round(v) for v in coords)
        for color, width in (("white", 5), ("#bd6500", 3)):
            if task == "box":
                draw.rectangle(xy, outline=color, width=width)
            else:
                x, y = xy
                draw.ellipse((x - 7, y - 7, x + 7, y + 7), outline=color, width=width)
                draw.line((x - 12, y, x + 12, y), fill=color, width=width)
                draw.line((x, y - 12, x, y + 12), fill=color, width=width)
    caption = (
        (instruction or "")
        .removesuffix(" Selected point: <point>.")
        .removesuffix(" Selected rectangle: <bbox>.")
    )
    if not caption:
        caption = (
            "Locate the object at the marked point."
            if task == "point"
            else "Locate the object inside the marked rectangle."
        )
    size = max(14, min(24, photo.width // 32))
    for family in ("NotoSansCJK-Regular.ttc", "DejaVuSans.ttf"):
        try:
            font = ImageFont.truetype(family, size)
            break
        except OSError:
            continue
    else:
        font = ImageFont.load_default()
    margin = min(14, max(1, photo.width // 20))
    limit = max(1, photo.width - 2 * margin)
    legend = "Blue wireframe: prediction" + ("   |   Orange: input " + task if coords is not None else "")

    def wrap(text):
        line = ""
        for word in text.split():
            candidate = (line + " " + word).strip()
            if line and font.getlength(candidate) > limit:
                yield line
                line = ""
            for ch in (" " if line else "") + word:
                if line and font.getlength(line + ch) > limit:
                    yield line
                    line = ""
                line += ch
        if line:
            yield line

    rows = [*wrap(legend), *wrap("Prompt: " + caption)]
    leading = sum(font.getmetrics()) + 3 if hasattr(font, "getmetrics") else size + 6
    panel = Image.new("RGB", (photo.width, photo.height + 2 * margin + leading * len(rows)), "#fafafa")
    panel.paste(photo)
    ink = ImageDraw.Draw(panel)
    for i, row in enumerate(rows):
        ink.text((margin, photo.height + margin + i * leading), row, fill="#191919", font=font)
    return panel


def result_reference(path, run_directory):
    """Store media paths relative to the directory containing prediction.json."""
    return os.path.relpath(path, run_directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Path to one RGB image")
    parser.add_argument(
        "--type",
        type=int,
        choices=range(len(TASK_IDS)),
        help=", ".join(f"{i}: {TASKS[t]}" for i, t in enumerate(TASK_IDS)),
    )
    parser.add_argument("--prompt", help="Text, or original-pixel JSON coordinates [x,y] / [x1,y1,x2,y2]")
    parser.add_argument("--example", help="Run a named example from demo/prompts.json (default: washing-machine)")
    parser.add_argument("--list-examples", action="store_true", help="List built-in examples and exit")
    parser.add_argument(
        "--depth", type=Path, help="Registered depth map in millimeters (.npy, .npz, or depth PNG)"
    )
    parser.add_argument(
        "--checkpoint", type=Path, default=Path(os.getenv("ARCHEONE_CHECKPOINT", ROOT / "models/ArcheOne-3D"))
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "output/inference",
        help="Parent directory for new result folders",
    )
    args = parser.parse_args()
    if args.list_examples or args.example or all(v is None for v in (args.type, args.prompt, args.image)):
        examples = {row["id"]: row for row in json.loads(EXAMPLES.read_text(encoding="utf-8"))}
        if args.list_examples:
            print(json.dumps(list(examples.values()), indent=2, ensure_ascii=False))
            return
        if any(v is not None for v in (args.type, args.prompt, args.image, args.depth)):
            parser.error("Use either a built-in example or --type, --prompt, --image and optional --depth.")
        key = args.example or "washing-machine"
        if key not in examples:
            parser.error(f"Unknown example {key!r}; use --list-examples.")
        ex = examples[key]
        args.type, args.prompt, args.image = ex["type"], ex["prompt"], EXAMPLES.parent / ex["image"]
        args.depth = EXAMPLES.parent / ex["depth"] if ex.get("depth") else None
    elif any(v is None for v in (args.type, args.prompt, args.image)):
        parser.error("Custom inference requires --type, --prompt, and --image together.")
    image_path = Path(os.path.relpath(args.image.expanduser()))
    depth = Path(os.path.relpath(args.depth.expanduser())) if args.depth else None
    args.output_dir = Path(os.path.relpath(args.output_dir.expanduser()))
    args.checkpoint = Path(os.path.relpath(args.checkpoint.expanduser()))
    weights = Path(os.path.relpath(os.getenv("WILDCAMERA_CHECKPOINT", ROOT / "models/wild_camera_all.pth")))
    if not weights.is_file() or not args.checkpoint.is_dir():
        parser.error(f"Expected camera weights at {weights} and model checkpoint at {args.checkpoint}")
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    if depth:
        check_depth(depth, image.size)
    task = TASK_IDS[args.type]
    try:
        prompt, coords = parse_prompt(task, args.prompt, image.size)
    except ValueError as exc:
        parser.error(str(exc))
    k = calibrate(image, weights)

    from integrations.archeone_eval.adapter import parse_boxes
    from integrations.archeone_eval.backend import ModelBackend

    item = {
        "messages": task_messages(task, "with_depth" if depth else "wo_depth", k.tolist(), prompt),
        "images": [str(image_path)],
        "depths": [str(depth)] if depth else [],
        "camera_intrinsic": k.tolist(),
        "input_bbox_2d": coords if task == "box" else None,
        "input_point_2d": coords if task == "point" else None,
    }
    backend = ModelBackend(
        str(args.checkpoint),
        inference_py_path=ROOT / "ms-swift/qwen_inference.py",
        full_model=True,
        max_new_tokens=2048 if task == "natural_language" else 512,
    )
    (response,) = backend.generate([item])
    boxes = [
        b
        for b in parse_boxes(response)
        if isinstance(b["label"], str) and np.isfinite(b["bbox_3d"]).all() and min(b["bbox_3d"][3:6]) > 0
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = Path(mkdtemp(prefix=image_path.stem + "-", dir=args.output_dir))
    data = {
        "path_base": "prediction.json directory",
        "image": result_reference(image_path, out),
        "task": task,
        "type": args.type,
        "depth": result_reference(depth, out) if depth else None,
        "messages": item["messages"],
        "prompt": item["messages"][-1]["content"],
        "instruction": prompt,
        "annotation_pixels": coords,
        "camera_intrinsic": k.tolist(),
        "boxes": boxes,
        "raw_response": response,
    }
    (out / "prediction.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    render_prediction(image, boxes, k, task, coords, prompt).save(out / "overlay.png")
    print(json.dumps(boxes, indent=2, ensure_ascii=False))
    if not boxes:
        print("No valid 3D boxes returned; see raw_response in prediction.json.")
    print(f"Results: {out}/prediction.json and {out}/overlay.png")


if __name__ == "__main__":
    main()
