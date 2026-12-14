import numpy as np

from integrations.archeone_eval.adapter import ModelAdapter, parse_boxes


class FakeBackend:
    def generate(self, inputs):
        return [
            '[{"bbox_3d":[0,0,5,1,1,1,0,0,0],"label":"chair"}]'
            for _ in inputs
        ]


def _sample():
    return {
        "img_id": 42,
        "img": {"K": np.eye(3).tolist(), "height": 100, "width": 100},
        "boxes2d": np.array([[40.0, 40.0, 60.0, 60.0]], dtype=np.float32),
        "class_ids": np.array([1]),
    }


def test_parser_accepts_truncated_array_and_strips_fence():
    text = '```json\n[{"bbox_3d":[0,0,5,1,1,1,0,0,0],"label":"chair"},'
    assert len(parse_boxes(text)) == 1


def test_adapter_uses_dataset_class_id_and_returns_shapes():
    adapter = ModelAdapter(FakeBackend(), task="box", depth_mode="wo_depth")
    output = adapter(_sample(), image_path="img.jpg", categories=["table", "chair"])
    assert output.boxes[0].shape == (1, 4)
    assert output.boxes3d[0].shape == (1, 10)
    assert output.class_ids[0].tolist() == [1]
    assert adapter.last_records[0]["image_id"] == 42
    assert adapter.last_records[0]["depths"] == []


def test_adapter_returns_empty_tensors_without_gt():
    sample = dict(_sample(), boxes2d=np.zeros((0, 4), np.float32), class_ids=np.zeros((0,), int))
    output = ModelAdapter(FakeBackend(), task="label", depth_mode="wo_depth")(
        sample, image_path="img.jpg", categories=["table", "chair"])
    assert output.boxes3d[0].shape == (0, 10)
    assert output.class_ids[0].shape == (0,)
