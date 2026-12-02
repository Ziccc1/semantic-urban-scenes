"""Paired PrITTI mask ablation and constrained selection."""

import os
import time
import numpy as np
import torch

GROUND = ("ground", "terrain", "sidewalk", "parking", "road")
MASKS = {"narrow": (2, 0), "current": (4, 1), "wide": (8, 2)}


def ground_layers(raster):
    return np.stack([getattr(raster, key).data for key in GROUND])


def composite(raster):
    layers = ground_layers(raster)
    heights = np.where(np.isfinite(layers), layers, np.inf)
    height = heights.min(axis=0)
    return height, np.where(np.isfinite(height), heights.argmin(axis=0) + 1, 0)


def retention(initial, candidate, mask, first_vector, candidate_vector, config):
    old, old_class = composite(initial)
    new, new_class = composite(candidate)
    protected = mask[0, 0].detach().cpu().numpy().astype(bool)
    rows, cols = old.shape
    ry, rx = rows // protected.shape[0], cols // protected.shape[1]
    assert (rows, cols) == (ry * protected.shape[0], rx * protected.shape[1])
    protected_pixels = protected.repeat(ry, axis=0).repeat(rx, axis=1)
    same = protected_pixels & (old_class == new_class) & (old_class != 0)
    relevant = protected_pixels & ((old_class != 0) | (new_class != 0))
    changed = np.count_nonzero(relevant & (old_class != new_class))

    def counts(vector):
        result = {}
        for name in vars(vector):
            element = getattr(vector, name)
            states = np.asarray(element.states)
            occupied = np.asarray(element.mask).reshape(-1) > config.threshold
            x, y = states[occupied, 0], states[occupied, 1]
            iy = np.floor((64 - x) * protected.shape[0] / 64).astype(int)
            ix = np.floor((y + 32) * protected.shape[1] / 64).astype(int)
            inside = (iy >= 0) & (iy < protected.shape[0]) & (ix >= 0) & (ix < protected.shape[1])
            result[name] = int(protected[iy[inside], ix[inside]].sum())
        return result

    old_counts, new_counts = counts(first_vector), counts(candidate_vector)
    return {
        "protected_relevant_cells": int(relevant.sum()),
        "protected_changed_cells": int(changed),
        "protected_class_change_rate": changed / int(relevant.sum()) if relevant.any() else None,
        "protected_height_p95_m": float(np.percentile(np.abs(new[same] - old[same]), 95)) if same.any() else None,
        "protected_object_count_delta": {key: new_counts[key] - value for key, value in old_counts.items()},
    }


def evaluate_candidates(first, initial, before, runs, keep, seed, strategy,
                        config, sample, decode, previous, check, save_candidate):
    repetitions = int(os.getenv("PRITTI_CANDIDATE_SEEDS", "3"))
    if repetitions < 1:
        raise ValueError("PRITTI_CANDIDATE_SEEDS must be positive")
    latent = first[0][0].unsqueeze(0)
    first_vector = first[2][0].torch_to_numpy(apply_sigmoid=True).denormalize(config)
    items, winner, winner_mask, best = [], first, None, None
    for width, (depth, padding) in MASKS.items():
        mask = torch.ones_like(keep)
        factor = initial.road.data.shape[-1] // mask.shape[-1]
        for run in runs:
            left = max(0, int(run[0]) // factor - padding)
            right = min(mask.shape[-1], int(run[-1]) // factor + padding + 1)
            mask[..., 16 - depth:16, left:right] = 0
        mask = torch.maximum(mask, keep)
        for index in range(repetitions):
            retry_seed = seed + 10000 * (index + 1)
            start = time.perf_counter()
            candidate = sample(latent, mask, retry_seed)
            raster = decode(candidate)
            seam, _ = check(previous, raster)
            vector = candidate[2][0].torch_to_numpy(apply_sigmoid=True).denormalize(config)
            metrics = retention(initial, raster, mask, first_vector, vector, config)
            torch.cuda.synchronize()
            item = {"id": f"{width}-{index + 1}", "mask": width, "seed": retry_seed,
                    "seam": seam, "retention": metrics, "seconds": time.perf_counter() - start}
            improves = seam["missing_columns"] < before["missing_columns"]
            height = seam["road_height_p95_m"]
            baseline_height = before["road_height_p95_m"]
            rate = metrics["protected_class_change_rate"]
            retained_height = metrics["protected_height_p95_m"]
            gates = {
                "missing": improves,
                "seam_height": height is not None and (baseline_height is None or height <= baseline_height + .05),
                "class_retention": rate is not None and rate <= .02,
                "height_retention": retained_height is not None and retained_height <= .15,
            }
            item["gates"] = gates
            item["selected"] = False
            item["eligible"] = improves if strategy == "D" else all(gates.values())
            rank = ((seam["missing_columns"],) if strategy == "D" else
                    (seam["missing_columns"], height if height is not None else float("inf"),
                     rate if rate is not None else float("inf")))
            items.append(item)
            if save_candidate:
                save_candidate(item["id"], candidate, raster, mask)
            if item["eligible"] and (best is None or rank < best[0]):
                best = (rank, item)
                winner, winner_mask = candidate, mask.detach().cpu().numpy()
    if best:
        best[1]["selected"] = True
    eligible = [item for item in items if item["gates"]["missing"]]
    missing_only = min(eligible, key=lambda item: item["seam"]["missing_columns"], default=None)
    constrained = min(
        (item for item in items if all(item["gates"].values())),
        key=lambda item: (
            item["seam"]["missing_columns"], item["seam"]["road_height_p95_m"],
            item["retention"]["protected_class_change_rate"],
        ),
        default=None,
    )
    for item in items:
        item["missing_only_choice"] = item is missing_only
        item["constrained_choice"] = item is constrained
    return winner, items, winner_mask
