"""Constrained +X repair of decoded PrITTI road rasters."""

from functools import lru_cache
import os
import time

import numpy as np
from scipy.ndimage import label
import torch

from abc_step import check_roads
from road_repair_geometry import (
    BUILDINGS, GENERATED_EDGE, GROUND, SEAM, SIZE, footprint, height_context, input_channels, stitch,
)
from road_repair_model import load_model, rule_repair

MAX_SURFACE_DELTA_M = .35
GENERATED_CONTEXT = slice(GENERATED_EDGE + 1 - SEAM, GENERATED_EDGE + 1)


def editable_band(runs):
    edit = np.zeros((2 * SEAM, SIZE), dtype=bool)
    for run in runs:
        edit[SEAM - 14:SEAM, max(0, run[0] - 6):min(SIZE, run[-1] + 7)] = True
    return edit


def repair_arrays(previous, generated, buildings, method, model=None, threshold=None, device="cpu"):
    start = time.perf_counter()
    before, runs = check_roads(previous[-1], generated[-1])
    if not runs:
        return generated[-1], {"before": before, "after": before, "adopted": False,
                               "reason": "not_triggered", "seconds": time.perf_counter() - start}

    layers = stitch(previous, generated)
    blocked = stitch(np.zeros_like(buildings), buildings)
    road = np.isfinite(layers[-1])
    edit = editable_band(runs)
    visible, nearest = height_context(layers[:-1], layers[-1])
    if method == "rule":
        proposed = rule_repair(road, edit, blocked)
    elif method == "unet":
        features = input_channels(road, edit, visible, nearest, blocked)
        with torch.inference_mode():
            logits = model(torch.from_numpy(features[None]).to(device))[0].cpu().numpy()
        proposed = logits >= np.log(threshold / (1 - threshold))
    else:
        raise ValueError(f"Unknown repair method {method!r}")

    # The upstream mesh takes the lowest Z layer. Preserve sidewalk and allow
    # replacement of other ground surfaces only within the metric height tolerance.
    sidewalk = np.isfinite(layers[2]) & (layers[2] == visible)
    comparable = ~np.isfinite(visible) | (np.abs(visible - nearest) <= MAX_SURFACE_DELTA_M)
    additions = proposed & edit & ~road & ~blocked & ~sidewalk & comparable & np.isfinite(nearest)
    heights = np.where(np.isfinite(visible), np.minimum(nearest, visible - .001), nearest)
    old_edge = layers[-1, SEAM]
    additions[SEAM - 1] &= (~np.isfinite(old_edge)
                              | (np.abs(heights[SEAM - 1] - old_edge) <= MAX_SURFACE_DELTA_M))

    components, _ = label(road | additions)
    added_ids = np.unique(components[additions])
    allowed_ids = np.intersect1d(components[:SEAM][road[:SEAM]], components[SEAM:][road[SEAM:]])
    additions &= np.isin(components, np.intersect1d(added_ids, allowed_ids))
    false_merges = 0
    for side in (slice(0, SEAM), slice(SEAM, None)):
        old_components, _ = label(road[side])
        sizes = np.bincount(old_components.ravel())
        for component in np.unique(components[additions]):
            ids = np.unique(old_components[components[side] == component])
            if np.count_nonzero((ids > 0) & (sizes[ids] >= 4)) > 1:
                false_merges += 1
                additions &= components != component

    repaired = generated[-1].copy()
    np.copyto(repaired[GENERATED_CONTEXT], heights[:SEAM], where=additions[:SEAM])
    candidate, _ = check_roads(previous[-1], repaired)
    old_height, new_height = before["road_height_p95_m"], candidate["road_height_p95_m"]
    improved = candidate["missing_columns"] < before["missing_columns"]
    height_ok = new_height is not None and (old_height is None or new_height <= old_height + .05)
    adopted = improved and height_ok
    full_edit = np.zeros_like(buildings)
    full_edit[GENERATED_CONTEXT] = edit[:SEAM]
    final = repaired if adopted else generated[-1]
    changed = np.isfinite(final) & ~np.isfinite(generated[-1])
    return final, {
        "before": before, "candidate": candidate, "after": candidate if adopted else before,
        "adopted": adopted, "reason": "improved" if adopted else ("height" if improved else "no_improvement"),
        "added_cells": int(changed.sum()), "blocked_merge_components": false_merges,
        "new_building_overlap": int((changed & buildings).sum()),
        "protected_changes": int((changed & ~full_edit).sum()),
        "seconds": time.perf_counter() - start,
    }


@lru_cache(maxsize=2)
def configured_model(path, device):
    return load_model(path, device)


def building_mask(vector, config):
    from pritti.common.visualization.dummy import get_object_layout

    vector = vector.torch_to_numpy(apply_sigmoid=True).denormalize(config)
    buildings = np.zeros((SIZE, SIZE), dtype=bool)
    for name in BUILDINGS:
        element = getattr(vector, name)
        for state, occupancy in zip(element.states, element.mask.reshape(-1)):
            if occupancy > config.threshold:
                footprint(buildings, get_object_layout(name, 0, state)["vertices"])
    return buildings


def repair_raster(previous, initial, vector, config):
    device = os.environ.get("PRITTI_ROAD_REPAIR_DEVICE", "cuda")
    model, threshold = configured_model(os.environ["PRITTI_ROAD_REPAIR_WEIGHTS"], device)
    buildings = building_mask(vector, config)
    layers = lambda raster: np.stack([getattr(raster, name).data for name in GROUND])
    repaired, record = repair_arrays(layers(previous), layers(initial), buildings, "unet",
                                     model, threshold, device)
    if not record["adopted"]:
        return None, record
    output = initial.clone()
    added = np.isfinite(repaired) & ~np.isfinite(initial.road.data)
    output.road.data[added] = repaired[added]
    output.road.mask[added] = 0
    return output, record
