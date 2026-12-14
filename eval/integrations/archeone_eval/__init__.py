"""Isolated ms-swift evaluation adapter for 3D grounding."""

from .geometry import (
    box9d_to_eval_box,
    corners_to_box9d,
)

__all__ = ["box9d_to_eval_box", "corners_to_box9d"]
