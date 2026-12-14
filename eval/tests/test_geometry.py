import numpy as np

from integrations.archeone_eval.geometry import (
    box9d_to_corners,
    box9d_to_eval_box,
    corners_to_box9d,
)


def test_random_round_trip_corners():
    rng = np.random.default_rng(42)
    for _ in range(100):
        center = rng.uniform([-3.0, -2.0, 1.0], [3.0, 2.0, 20.0])
        sizes = rng.uniform(0.05, 4.0, size=3)
        angles = rng.uniform(-1.0, 1.0, size=3)
        original = box9d_to_corners(np.r_[center, sizes, angles])
        recovered = corners_to_box9d(original)
        rebuilt = box9d_to_corners(recovered)
        assert np.max(np.linalg.norm(rebuilt - original, axis=1)) < 1e-8


def test_normalized_yaw_is_scaled_to_radians():
    box = np.array([0.0, 0.0, 5.0, 2.0, 1.0, 1.0, 0.0, 0.0, 0.5])
    corners = box9d_to_corners(box)
    expected = np.array([
        [0.5, -1.0, 4.5],
        [0.5, 1.0, 4.5],
        [-0.5, 1.0, 4.5],
        [-0.5, -1.0, 4.5],
        [0.5, -1.0, 5.5],
        [0.5, 1.0, 5.5],
        [-0.5, 1.0, 5.5],
        [-0.5, -1.0, 5.5],
    ])
    assert np.allclose(corners, expected)
    box_eval = box9d_to_eval_box(box)
    assert np.allclose(box_eval[6:10], [np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)])


def test_shape_mapping_is_explicit():
    box = np.array([1.0, -2.0, 8.0, 0.4, 1.2, 2.0, 0.3, -0.2, 1.0])
    box_eval = box9d_to_eval_box(box)
    assert np.allclose(box_eval[:3], box[:3])
    assert np.allclose(box_eval[3:6], [box[5], box[3], box[4]])
    assert np.isclose(np.linalg.norm(box_eval[6:10]), 1.0)
