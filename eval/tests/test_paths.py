"""Runner paths survive a scoring process started in a different directory."""
import io
import os
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from integrations.archeone_eval import run_jsonl
from integrations.archeone_eval.paths import manifest_path
from integrations.archeone_eval.run import _depth_input, _image_input


def test_packed_media(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    stream = io.BytesIO()
    Image.new("RGB", (3, 2), "red").save(stream, "PNG")
    dataset = SimpleNamespace(dataset_name="packed", _resolve_data_path=lambda s: s,
                              data_backend={"key": stream.getvalue()},
                              get_depth_map=lambda sample: np.ones((2, 3)))
    sample = {"img": {"file_path": "key"}, "img_id": 3, "depth_filename": "packed-depth"}
    image = Path(_image_input(dataset, sample, tmp_path / "out/images"))
    depth = Path(_depth_input(dataset, sample, tmp_path / "out/depths"))
    assert not image.is_absolute() and not depth.is_absolute()
    with Image.open(image) as im, np.load(depth) as d:
        assert im.getpixel((0, 0)) == (255, 0, 0)
        assert (d["depth"] == 1000).all()


def test_jsonl_runtime_and_export_paths(tmp_path, monkeypatch):
    launch = tmp_path / "launch"
    launch.mkdir()
    monkeypatch.chdir(launch)
    root = tmp_path / "bench"
    root.mkdir()
    for name in ("rgb.jpg", "depth.npz"):
        (root / name).touch()
        Path(name).touch()  # decoy: the dataset root is authoritative
    monkeypatch.setenv("ARCHEONE_BENCH_ROOT", str(root))
    row = {"id": "x", "images": ["rgb.jpg"], "messages": [],
           "meta_info": {"image_id": 1, "image_width": 10, "image_height": 10,
                         "camera_intrinsic": np.eye(3).tolist(), "category_name": "cup",
                         "depth_paths": ["depth.npz"]}}
    Path("requests.jsonl").write_text(json.dumps(row) + "\n")
    Path("gt.json").write_text(json.dumps({"categories": [{"name": "cup"}],
                                          "annotations": [{"image_id": 1, "category_name": "cup",
                                                           "bbox3D_cam": np.zeros((8, 3)).tolist(),
                                                           "center_cam": [0, 0, 2]}]}))

    class Backend:
        def __init__(self, *args, **kwargs):
            pass

        def generate(self, items):
            for k, name in [("images", "rgb.jpg"), ("depths", "depth.npz")]:
                path = Path(items[0][k][0])
                assert not path.is_absolute() and path.resolve() == root / name
            return ["[]"]

    monkeypatch.setattr(run_jsonl, "ModelBackend", Backend)
    run_jsonl.main(["--requests-jsonl", "requests.jsonl", "--ground-truth", "gt.json",
                    "--prompt-style", "description", "--depth-mode", "with_depth",
                    "--checkpoint", "model", "--inference-py", "infer.py", "--output-dir", "out"])
    out = launch / "out"
    monkeypatch.chdir(tmp_path)
    m = json.loads((out / "run_manifest.json").read_text())
    for key, name in [("ground_truth", "gt.json"), ("requests_jsonl", "requests.jsonl")]:
        assert not Path(m[key]).is_absolute()
        assert Path(manifest_path(out, m, key)).resolve() == launch / name
    assert Path(manifest_path(out, m, "config")).is_file()
    record = json.loads((out / "requests_responses.jsonl").read_text())
    for field, name in [(record["image"], "rgb.jpg"), (record["depths"][0], "depth.npz")]:
        assert not Path(field).is_absolute() and (out / field).resolve() == root / name

    # Score from the unrelated cwd, writing metrics outside the run directory.
    from scripts import compute_eval_metrics as metrics
    from integrations.archeone_eval import run

    def load_config(name):
        assert Path(name).samefile(manifest_path(out, m, "config"))
        assert Path(os.environ["ARCHEONE_EVAL_GROUND_TRUTH"]).samefile(launch / "gt.json")
        return object()

    monkeypatch.setattr(run, "_load_config", load_config)
    monkeypatch.setattr(run, "_make_evaluators", lambda config: [])
    monkeypatch.setenv("ARCHEONE_EVAL_GROUND_TRUTH", "")
    scorer, field = metrics, "ground_truth"
    output = tmp_path / (field + ".json")
    assert scorer.main(["--run-dir", str(out), "--output", str(output)]) == 0
    result = json.loads(output.read_text())
    assert not Path(result[field]).is_absolute()
    assert (output.parent / result[field]).samefile(launch / "gt.json")
