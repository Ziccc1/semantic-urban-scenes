import numpy as np

HALF_WINDOW_M = 25.6

def rigid(angle, shift=(0, 0)):
    cos, sin = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    return np.array([[cos, -sin, shift[0]], [sin, cos, shift[1]], [0, 0, 1]])

def footprint_gaps(centers, axes, previous_centers, previous_axes):
    """Largest separating-axis gap for each pair of oriented square footprints."""
    offsets = centers[:, None] - previous_centers[None]
    candidate_projections = np.abs(np.einsum("nki,nmi->nmk", axes, offsets))
    previous_projections = np.abs(np.einsum("mki,nmi->nmk", previous_axes, offsets))
    radii = np.abs(np.einsum("nki,mji->nmkj", axes, previous_axes))
    candidate_axis_gaps = candidate_projections - HALF_WINDOW_M * (1 + radii.sum(axis=-1))
    previous_axis_gaps = previous_projections - HALF_WINDOW_M * (1 + radii.sum(axis=-2))
    return np.maximum(candidate_axis_gaps.max(axis=-1), previous_axis_gaps.max(axis=-1))
