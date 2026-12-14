"""The 3D-box geometry protocol shared by model inference and evaluation.

Wire angles are normalized by pi and decoded to radians before applying
``Rz(yaw) @ Ry(pitch) @ Rx(roll)``.  No legacy/builder axis remapping applies.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def _rotation_from_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx


def _euler_from_rotation(rotation: np.ndarray) -> tuple[float, float, float]:
    rotation = np.asarray(rotation, dtype=np.float64)
    value = float(np.clip(-rotation[2, 0], -1.0, 1.0))
    pitch = math.asin(value)
    cos_pitch = math.cos(pitch)
    if abs(cos_pitch) > 1e-8:
        roll = math.atan2(rotation[2, 1], rotation[2, 2])
        yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    else:
        roll = math.atan2(-rotation[1, 2], rotation[1, 1])
        yaw = 0.0
    return roll, pitch, yaw


def corners_to_box9d(corners: Sequence[Sequence[float]]) -> np.ndarray:
    """Convert ``bbox3D_cam`` corners to the model's nine values."""
    corners = np.asarray(corners, dtype=np.float64)
    if corners.shape != (8, 3):
        raise ValueError(f"Expected corners with shape (8, 3), got {corners.shape}")
    if not np.isfinite(corners).all():
        raise ValueError("Corners contain non-finite values")

    center = corners.mean(axis=0)
    x_edges = [corners[1] - corners[0], corners[2] - corners[3],
               corners[5] - corners[4], corners[6] - corners[7]]
    y_edges = [corners[3] - corners[0], corners[2] - corners[1],
               corners[7] - corners[4], corners[6] - corners[5]]
    z_edges = [corners[4] - corners[0], corners[5] - corners[1],
               corners[7] - corners[3], corners[6] - corners[2]]
    x_vec, y_vec, z_vec = (np.mean(edges, axis=0) for edges in (x_edges, y_edges, z_edges))
    sizes = np.array([
        np.mean([np.linalg.norm(edge) for edge in x_edges]),
        np.mean([np.linalg.norm(edge) for edge in y_edges]),
        np.mean([np.linalg.norm(edge) for edge in z_edges]),
    ])
    if np.any(sizes <= 0):
        raise ValueError(f"Degenerate box sizes: {sizes.tolist()}")
    rotation = np.stack([
        x_vec / np.linalg.norm(x_vec),
        y_vec / np.linalg.norm(y_vec),
        z_vec / np.linalg.norm(z_vec),
    ], axis=1)
    if np.linalg.det(rotation) < 0:
        rotation[:, 2] *= -1.0
    roll, pitch, yaw = _euler_from_rotation(rotation)
    return np.array(
        [*center, *sizes, roll / math.pi, pitch / math.pi, yaw / math.pi],
        dtype=np.float64,
    )


def box9d_to_corners(box9d: Sequence[float]) -> np.ndarray:
    """Reconstruct ordered corners from the model's nine values."""
    values = np.asarray(box9d, dtype=np.float64)
    if values.shape != (9,) or not np.isfinite(values).all():
        raise ValueError("A box must contain nine finite values")
    if np.any(values[3:6] <= 0):
        raise ValueError("Box sizes must be positive")
    center, sizes = values[:3], values[3:6]
    rotation = _rotation_from_euler(*(values[6:9] * math.pi))
    signs = np.array([
        [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
    ], dtype=np.float64)
    return center[None, :] + (signs * (sizes / 2.0)[None, :]) @ rotation.T


def _matrix_to_quaternion_wxyz(rotation: np.ndarray) -> np.ndarray:
    """Convert a proper rotation matrix to Vis4D's [w,x,y,z] quaternion."""
    m = np.asarray(rotation, dtype=np.float64)
    trace = float(np.trace(m))
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2.0
        q = np.array([(trace + 1.0) / s, (m[2, 1] - m[1, 2]) / s,
                      (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    else:
        i = int(np.argmax(np.diag(m)))
        if i == 0:
            s = math.sqrt(max(1.0 + m[0, 0] - m[1, 1] - m[2, 2], 1e-15)) * 2
            q = np.array([(m[2, 1] - m[1, 2]) / s, s / 4,
                          (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
        elif i == 1:
            s = math.sqrt(max(1.0 - m[0, 0] + m[1, 1] - m[2, 2], 1e-15)) * 2
            q = np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s,
                          s / 4, (m[1, 2] + m[2, 1]) / s])
        else:
            s = math.sqrt(max(1.0 - m[0, 0] - m[1, 1] + m[2, 2], 1e-15)) * 2
            q = np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s,
                          (m[1, 2] + m[2, 1]) / s, s / 4])
    q /= np.linalg.norm(q)
    return q


def box9d_to_eval_box(box9d: Sequence[float]) -> np.ndarray:
    """Return Vis4D 10D ``[cx,cy,cz,w,l,h,qw,qx,qy,qz]``."""
    values = np.asarray(box9d, dtype=np.float64)
    rotation = _rotation_from_euler(*(values[6:9] * math.pi))
    # Vis4D OpenCV boxes use [w,l,h] while the model values are local [x,y,z].
    return np.array([
        *values[:3], values[5], values[3], values[4],
        *_matrix_to_quaternion_wxyz(rotation),
    ], dtype=np.float64)
