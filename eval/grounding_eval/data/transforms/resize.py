"""Resize transformation."""

from __future__ import annotations

import math

import numpy as np
from vis4d.common.typing import NDArrayF32
from vis4d.data.const import CommonKeys as K
from vis4d.data.transforms.base import Transform
from vis4d.data.transforms.resize import ResizeParam


@Transform(K.images, ["transforms.resize", K.input_hw])
class GenResizeParameters:
    """Generate the parameters for a resize operation."""

    def __init__(
        self, shape: tuple[int, int], scales: tuple[float, float] | float = 1.0
    ) -> None:
        """Create a new instance of the class."""
        self.shape = shape
        self.scales = scales

    def __call__(
        self, images: list[NDArrayF32]
    ) -> tuple[list[ResizeParam], list[tuple[int, int]]]:
        """Compute the parameters and put them in the data dict."""
        if isinstance(self.scales, float):
            random_scale = self.scales
        else:
            random_scale = np.random.uniform(self.scales[0], self.scales[1])

        shape = (
            math.ceil(self.shape[0] * random_scale - 0.5),
            math.ceil(self.shape[1] * random_scale - 0.5),
        )

        output_ratio = shape[1] / shape[0]

        image = images[0]

        input_h, input_w = (image.shape[1], image.shape[2])
        input_ratio = input_w / input_h

        if output_ratio > input_ratio:
            scale = shape[0] / input_h
        else:
            scale = shape[1] / input_w

        target_shape = (
            math.ceil(input_h * scale - 0.5),
            math.ceil(input_w * scale - 0.5),
        )

        scale_factor = (target_shape[0] / input_h, target_shape[1] / input_w)

        resize_params = [
            ResizeParam(target_shape=target_shape, scale_factor=scale_factor)
        ] * len(images)
        target_shapes = [target_shape] * len(images)

        return resize_params, target_shapes
