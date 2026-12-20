"""Metric raster conventions shared by paired data and +X repair."""

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import ConvexHull

GROUND = ("ground", "terrain", "sidewalk", "parking", "road")
BUILDINGS = ("construction_big", "construction_small")
PIXEL_M = 0.25
SIZE = 256
CONTEXT = 32
SEAM = CONTEXT
GENERATED_EDGE = 127


def stitch(previous, generated):
    """Place the +X extension above the original, with adjacent rows 31 and 32."""
    end = GENERATED_EDGE + 1
    return np.concatenate((generated[..., end - CONTEXT:end, :], previous[..., :CONTEXT, :]), axis=-2)


def footprint(grid, vertices, x_offset=0.0):
    """Rasterize a convex primitive projection at the source ray sample centers."""
    pixels = np.column_stack(((vertices[:, 1] + 32) / PIXEL_M,
                              (64 + x_offset - vertices[:, 0]) / PIXEL_M))
    if len(np.unique(pixels, axis=0)) < 3 or np.linalg.matrix_rank(pixels - pixels[0]) < 2:
        return
    hull = ConvexHull(pixels)
    c0, r0 = np.clip(np.floor(pixels.min(axis=0)).astype(int), 0, SIZE)
    c1, r1 = np.clip(np.ceil(pixels.max(axis=0)).astype(int), 0, SIZE)
    if r0 >= r1 or c0 >= c1:
        return
    rows, cols = np.mgrid[r0:r1, c0:c1] + 0.5
    inside = np.ones(rows.shape, dtype=bool)
    for a, b, c in hull.equations:
        inside &= a * cols + b * rows + c <= 1e-8
    grid[r0:r1, c0:c1] |= inside


def box_vertices(state, template):
    # Match PrITTI raw_feature_processing.get_transformation_matrix.
    lower = np.zeros((3, 3))
    lower[np.tril_indices(3)] = state[3:]
    scales, axes = np.linalg.eig(lower @ lower.T)
    if np.linalg.det(axes) < 0:
        axes[:, -1] *= -1
    return (template * scales) @ axes.T + state[:3]


def height_context(ground, observed_road):
    """Compute the observed surface and nearest observed road height in meters."""
    layers = np.concatenate((ground, observed_road[None]))
    visible = np.where(np.isfinite(layers), layers, np.inf).min(axis=0)
    visible[~np.isfinite(visible)] = np.nan
    if not np.isfinite(observed_road).any():
        return visible, np.full_like(observed_road, np.nan)
    indices = distance_transform_edt(~np.isfinite(observed_road), return_distances=False, return_indices=True)
    return visible, observed_road[tuple(indices)]


def input_channels(damaged, edit, visible, nearest, building):
    """Expose metric height relative to the nearest observed road surface."""
    valid = np.isfinite(visible)
    residual = np.nan_to_num(visible - nearest, nan=0.0).clip(-2, 2) / 2
    height = np.nan_to_num(visible, nan=0.0).clip(-12, 12) / 12
    return np.stack((damaged, edit, valid, height, residual, building)).astype(np.float32)
