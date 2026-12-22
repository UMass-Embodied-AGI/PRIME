"""Simulated depth sensor error (benchmark.depth_noise and depth_edge_filter, installed by benchmark_envs/factory.py).

The rendered RGB is never changed; only the depth the agent measures is. Depth noise is
``stereo_disparity_noise`` (StereoDepthNoise, SRU's stereo model), seeded by (scene seed, control step, camera) so
every consumer of one observation sees the same corrupted frame.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import zlib


@dataclass(frozen=True)
class StereoDepthNoise:
    """Parameters of ``stereo_disparity_noise`` (an active-stereo sensor such as a RealSense D455).

    ``seed`` seeds the per-frame noise together with the control step and camera. ``working_downsample`` is the
    integer factor between the rendered depth image and the resolution the simulated stereo matcher works at."""

    seed: int
    baseline_m: float
    filter_size: int
    inlier_threshold_range: tuple[float, float]
    match_prob_range: tuple[float, float]
    disparity_step_px: float
    min_depth_m: float
    max_depth_m: float
    working_downsample: int

    def __post_init__(self):
        import math

        def number(name, value):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f'depth_noise.{name} must be a finite number')
            return float(value)

        def interval(name, low_bound, high_bound):
            value = getattr(self, name)
            if not isinstance(value, (list, tuple)) or len(value) != 2:
                raise ValueError(f'depth_noise.{name} must be a [low, high] pair')
            low, high = (number(name, v) for v in value)
            if not low_bound <= low <= high <= high_bound:
                raise ValueError(f'depth_noise.{name} must satisfy {low_bound} <= low <= high <= {high_bound}')
            object.__setattr__(self, name, (low, high))

        for name in ('seed', 'filter_size', 'working_downsample'):
            value = getattr(self, name)
            if type(value) is not int or value < (0 if name == 'seed' else 1):
                raise ValueError(f'depth_noise.{name} must be a positive integer (seed: nonnegative)')
        if self.filter_size % 2 != 1:
            raise ValueError('depth_noise.filter_size must be odd')
        for name in ('baseline_m', 'disparity_step_px', 'min_depth_m', 'max_depth_m'):
            object.__setattr__(self, name, number(name, getattr(self, name)))
        if self.baseline_m <= 0 or self.disparity_step_px <= 0:
            raise ValueError('depth_noise.baseline_m and disparity_step_px must be positive')
        if not 0 <= self.min_depth_m < self.max_depth_m:
            raise ValueError('depth_noise needs 0 <= min_depth_m < max_depth_m')
        interval('inlier_threshold_range', -math.inf, math.inf)
        interval('match_prob_range', 0.0, 1.0)


def _sru_filter_kernels(filter_size):
    import numpy as np

    idx = np.arange(filter_size) - filter_size // 2
    sqr_radius = idx[:, None] ** 2 + idx[None, :] ** 2
    radius = np.sqrt(sqr_radius)
    weights = 1.0 / np.where(sqr_radius == 0, 1.0, radius)
    weights /= weights.sum()
    # As in SRU: the substitute (fill) neighbourhood compares the *squared* radius with filter_size.
    substitutes = (sqr_radius <= filter_size).astype(float)
    return weights, substitutes


def _sru_filter_disparity(disparity, valid, noise, rng):
    """SRU's DepthNoise.filter_disparity on one image: returns (output disparity, measured mask)."""
    import numpy as np
    from scipy.ndimage import correlate

    weights, substitutes = _sru_filter_kernels(noise.filter_size)
    # Random draws in SRU's order: per-image match probability, per-pixel match mask, per-image threshold.
    prob = rng.uniform(*noise.match_prob_range)
    random_mask = rng.random(disparity.shape) < prob
    # 1/r-weighted local mean (center weight 1); zero padding as F.conv2d(padding=center). Invalid input
    # pixels carry disparity 0 (no measurement), like the padding.
    weighted = correlate(disparity, weights, mode='constant', cval=0.0)
    differences = np.abs(disparity - weighted)
    # Statistics over the measurable (valid) pixels only; torch.std is the unbiased (ddof=1) estimate.
    sample = differences[valid]
    mean_diff = sample.mean() if sample.size else 0.0
    std_diff = (sample.std(ddof=1) if sample.size > 1 else 0.0) + 1e-6
    normalized = (differences - mean_diff) / std_diff
    threshold = rng.uniform(*noise.inlier_threshold_range)
    update = (normalized < threshold) & random_mask & valid
    quantized = np.round(disparity / noise.disparity_step_px) * noise.disparity_step_px
    # SRU fills every pixel with >= 1 matched neighbour (substitute kernel, center included) with the average of
    # its matched neighbours. As in the original this also overwrites the matched pixels themselves with that
    # average; every other pixel is invalid.
    filled = correlate(update * quantized, substitutes, mode='constant', cval=0.0)
    counts = correlate(update.astype(float), substitutes, mode='constant', cval=0.0) + 1e-9
    measured = counts >= 1
    return np.where(measured, filled / counts, 0.0), measured


def stereo_disparity_noise(depth, focal_px, noise, near, far, rng):
    """Active-stereo depth artifacts: unmatched pixels, edge dropout, fill smearing, disparity quantization.

    A NumPy port of ``DepthNoise`` (network/noise_utils/depth_noise.py) from SRU, Copyright (c) 2025 Fan Yang,
    Robotic Systems Lab, ETH Zurich, released under the MIT License:

        Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
        associated documentation files (the "Software"), to deal in the Software without restriction, including
        without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
        copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the
        following conditions: The above copyright notice and this permission notice shall be included in all
        copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
        KIND, EXPRESS OR IMPLIED.

    Unlike the original, only valid input pixels (finite, near < z < far) take part, and invalid input stays 0.

    ``noise.working_downsample`` = s runs the matcher at 1/s resolution (block-center samples, focal / s) and
    nearest-upsamples the measured mask and the disparity error, which is added to the full-resolution disparity so
    surface detail stays at the rendered resolution. Returns depth in ``depth``'s dtype; 0 = invalid.
    """
    import numpy as np

    clean = np.asarray(depth)
    z = clean.astype(float)
    valid = np.isfinite(z) & (z > near) & (z < far)
    fb = float(focal_px) * noise.baseline_m
    disparity = np.where(valid, fb / np.where(valid, z, 1.0), 0.0)
    s = noise.working_downsample
    height, width = z.shape
    if height % s or width % s:
        raise ValueError(f'depth image {height}x{width} is not divisible by working_downsample={s}')
    low_valid = valid[s // 2::s, s // 2::s]
    low_disparity = disparity[s // 2::s, s // 2::s] / s
    low_out, low_measured = _sru_filter_disparity(low_disparity, low_valid, noise, rng)
    error = np.where(low_measured & low_valid, low_out - low_disparity, 0.0) * s
    block = np.ones((s, s), dtype=bool)
    measured = np.kron(low_measured & low_valid, block).astype(bool)
    out_disparity = disparity + np.kron(error, block.astype(float))
    keep = measured & valid & (out_disparity > 0)
    out = np.zeros_like(z)
    out[keep] = fb / out_disparity[keep]
    out[(out > noise.max_depth_m) | (out < noise.min_depth_m)] = 0.0
    return out.astype(clean.dtype, copy=False)


@dataclass(frozen=True)
class DepthEdgeFilter:
    """Removal of depth pixels at depth discontinuities (a stereo sensor's flying pixels). A valid pixel is removed
    when some valid pixel in the ``window_px`` x ``window_px`` window around it is nearer or farther by more than
    ``relative_jump`` times its own depth."""

    window_px: int
    relative_jump: float

    def __post_init__(self):
        if type(self.window_px) is not int or self.window_px < 3 or self.window_px % 2 == 0:
            raise ValueError('depth_edge_filter.window_px must be an odd integer >= 3')
        if isinstance(self.relative_jump, bool) or not isinstance(self.relative_jump, (int, float)) \
                or not 0 < self.relative_jump < 1:
            raise ValueError('depth_edge_filter.relative_jump must be a number in (0, 1)')


def depth_edge_filter(depth, edge_filter):
    """``depth`` (metres, 0 = invalid) with the pixels at depth discontinuities set to 0 (DepthEdgeFilter)."""
    import numpy as np
    from scipy.ndimage import maximum_filter, minimum_filter

    depth = np.asarray(depth)
    valid = depth > 0
    farthest = maximum_filter(np.where(valid, depth, -np.inf), size=edge_filter.window_px, mode='nearest')
    nearest = minimum_filter(np.where(valid, depth, np.inf), size=edge_filter.window_px, mode='nearest')
    jump = edge_filter.relative_jump * depth
    remove = valid & ((farthest - depth > jump) | (depth - nearest > jump))
    out = depth.copy()
    out[remove] = 0
    return out


class MeasurementModel:
    """Callable ``DepthFrame -> DepthFrame``: the depth the agent measures. ``depth_noise`` (a StereoDepthNoise or
    None) is applied first, then ``depth_edge_filter`` (a DepthEdgeFilter or None)."""

    def __init__(self, depth_noise, depth_edge_filter):
        self.depth_noise = depth_noise
        self.depth_edge_filter = depth_edge_filter

    @classmethod
    def from_env(cls, env):
        variation = getattr(env, "scene_variation", None)
        depth_noise = getattr(variation, "depth_noise", None)
        edge_filter = getattr(variation, "depth_edge_filter", None)
        if depth_noise is None and edge_filter is None:
            return None
        return cls(depth_noise, edge_filter)

    def __call__(self, frame):
        import numpy as np

        if not frame.camera:
            raise ValueError("measurement model needs the depth frame's camera name")
        depth = frame.depth_m
        if self.depth_noise is not None:
            rng = np.random.default_rng(
                [self.depth_noise.seed, int(frame.source_control_step), zlib.crc32(frame.camera.encode())]
            )
            k = np.asarray(frame.intrinsics, dtype=float)
            if not np.isclose(k[0, 0], k[1, 1], rtol=1e-6):
                raise ValueError('stereo depth noise needs square pixels (fx == fy)')
            depth = stereo_disparity_noise(depth, k[0, 0], self.depth_noise, frame.near_m, frame.far_m, rng)
        if self.depth_edge_filter is not None:
            depth = depth_edge_filter(depth, self.depth_edge_filter)
        return replace(
            frame,
            depth_m=depth,
            intrinsics=np.array(frame.intrinsics, dtype=float, copy=True),
            camera_to_base=np.asarray(frame.camera_to_base, dtype=float),
        )
