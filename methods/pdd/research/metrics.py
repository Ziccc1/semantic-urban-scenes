"""CPU-only voxel geometry, conflict denominators and evaluation metrics."""

from itertools import combinations

import numpy as np
from scipy import ndimage as ndi

CLASSES = dict(building=1, pedestrian=4, pole=5, road=6, sidewalk=8, vehicle=10)


def rate(numerator, denominator):
    n, d = int(numerator), int(denominator)
    return {"n": n, "d": d, "value": n / d if d else None}


def clipped_window(offset, tile_shape, scene_shape):
    start = np.maximum(offset, 0)
    stop = np.minimum(np.add(offset, tile_shape[:2]), scene_shape[:2])
    if np.any(start >= stop):
        return None
    dst = tuple(slice(a, b) for a, b in zip(start, stop))
    src = tuple(slice(a-o, b-o) for a, b, o in zip(start, stop, offset))
    return dst, src


def coverage_count(tiles, offsets, shape):
    coverage = np.zeros(shape[:2], np.uint8)
    for tile, offset in zip(tiles, offsets, strict=True):
        window = clipped_window(offset, tile.shape, shape)
        if window is not None:
            coverage[window[0]] += 1
    return coverage


def pairs(tiles, offsets, shape):
    """Yield every unordered pair on its common, in-scene XY window."""
    for i, j in combinations(range(len(tiles)), 2):
        start = np.maximum(np.maximum(offsets[i], offsets[j]), 0)
        stop = np.minimum(np.minimum(np.add(offsets[i], tiles[i].shape[:2]),
                                     np.add(offsets[j], tiles[j].shape[:2])), shape[:2])
        if np.any(start >= stop):
            continue
        dst = tuple(slice(a, b) for a, b in zip(start, stop))
        local = [tuple(slice(a-o, b-o) for a, b, o in zip(start, stop, offsets[k]))
                 for k in (i, j)]
        yield i, j, dst, tiles[i][local[0]], tiles[j][local[1]]


def conflict_counts(tiles, offsets, shape, domains):
    names = ("label", "occupied_label", "occupied_free", "semantic", *CLASSES)
    # Axes are metric, numerator/denominator, X, Y, Z.
    pair = np.zeros((len(names), 2, *shape), dtype=np.uint8)
    detail = []
    for i, j, dst, a, b in pairs(tiles, offsets, shape):
        ao, bo = a != 0, b != 0
        different = a != b
        predicates = [(different, np.ones(a.shape, bool)), (different, ao | bo),
                      (ao ^ bo, ao | bo), (different & ao & bo, ao & bo)]
        predicates.extend(((a == label) ^ (b == label), (a == label) | (b == label))
                          for label in CLASSES.values())
        for k, (num, den) in enumerate(predicates):
            pair[k, 0][dst] += num
            pair[k, 1][dst] += den
        detail.append({"tiles": [i, j], "bounds_xy_half_open": [[int(s.start), int(s.stop)] for s in dst],
                       "geometric_voxels": a.size})
    totals = {}
    for scope, mask in domains.items():
        totals[scope] = {
            "unique_voxel": {name: rate(np.count_nonzero(n[mask]), np.count_nonzero(d[mask]))
                             for name, (n, d) in zip(names, pair)},
            "tile_pair_voxel": {name: rate(n[mask].sum(), d[mask].sum())
                                for name, (n, d) in zip(names, pair)}
        }
    charts = {}
    for scope, mask in domains.items():
        charts[f"{scope}_label_n"] = ((pair[0, 0] != 0) & mask).sum(axis=2).astype(np.uint8)
        charts[f"{scope}_label_d"] = ((pair[0, 1] != 0) & mask).sum(axis=2).astype(np.uint8)
        charts[f"{scope}_road_n"] = ((pair[names.index("road"), 0] != 0) & mask).sum(axis=2).astype(np.uint8)
    return {"domains": totals, "native_tile_pairs": detail}, charts


def owner_edges(owner):
    """Internal edges only, excluding boundaries with no prediction on a side."""
    valid = owner >= 0
    ex = (owner[1:] != owner[:-1]) & valid[1:] & valid[:-1]
    ey = (owner[:, 1:] != owner[:, :-1]) & valid[:, 1:] & valid[:, :-1]
    if owner.ndim == 3:
        ex, ey = ex.any(axis=2), ey.any(axis=2)
    return ex, ey


def distance_to_edges(ex, ey, xy_size):
    """Distances from cell centers to grid-edge segments, in metres."""
    nx, ny = ex.shape[0] + 1, ey.shape[1] + 1
    if not (ex.any() or ey.any()):
        return np.full((nx, ny), np.inf)
    line = np.zeros((2*nx+1, 2*ny+1), bool)
    x, y = np.where(ex)
    for delta in (0, 1, 2):
        line[2*(x+1), 2*y+delta] = True
    x, y = np.where(ey)
    for delta in (0, 1, 2):
        line[2*x+delta, 2*(y+1)] = True
    return ndi.distance_transform_edt(~line, sampling=np.asarray(xy_size)/2)[1::2, 1::2]


def align_to_fine(grid, fine_shape):
    factors, residue = np.divmod(fine_shape, grid.shape)
    if np.any(residue) or np.any(factors < 1):
        raise ValueError("Stage grid must divide fine XYZ")
    for axis, count in enumerate(factors):
        grid = np.repeat(grid, count, axis=axis)
    return grid


def roi_indices(lower, upper, shape, xy_limits):
    """Return half-open ranges for spatial intersection and center inclusion."""
    overlaps, centers = [], []
    for start, stop, count, limits in zip(lower[:2], upper[:2], shape[:2], xy_limits, strict=True):
        edges = np.linspace(start, stop, count+1)
        left, right = limits
        # Round only relative index units, so a boundary computed on another grid
        # is treated as coincident within numerical precision.
        frac = np.round((np.array([left, right])-start) / (stop-start) * count, 10)
        overlaps.append([max(0, min(count, int(np.floor(frac[0])))),
                         max(0, min(count, int(np.ceil(frac[1]))))])
        idx = np.searchsorted(np.arange(count)+0.5, frac, side="left")
        centers.append(idx.tolist())
    return {"intersecting": overlaps, "centers_inside": centers}


def box_mask(shape, limits):
    keep = np.zeros(shape, bool)
    keep[tuple(slice(a, b) for a, b in limits)] = True
    return keep


def binary_score(pred, truth, valid, require_truth=False):
    p, t = pred & valid, truth & valid
    tp = np.count_nonzero(p & t)
    union = np.count_nonzero(p | t)
    gt = np.count_nonzero(t)
    iou = rate(tp, union)
    if require_truth and not gt:
        iou = {**iou, "value": None, "reason": "zero GT positives"}
    return {"iou": iou, "recall": rate(tp, gt), "gt": int(gt), "pred": int(p.sum()),
            "tp": int(tp), "fp": int(p.sum()-tp), "fn": int(gt-tp)}


def scene_scores(pred, truth, valid):
    classes = {str(i): binary_score(pred == i, truth == i, valid, require_truth=True)
               for i in range(1, 11)}
    macro = [d["iou"]["value"] for d in classes.values() if d["iou"]["value"] is not None]
    return {"valid_xyz": int(valid.sum()), "valid_xy": int(valid.any(axis=2).sum()),
            "occupancy": binary_score(pred != 0, truth != 0, valid), "classes": classes,
            "semantic_miou": {"value": float(np.mean(macro)) if macro else None,
                              "gt_supported_classes": len(macro)}}


def class_footprint(volume, cls, valid):
    return ((volume == cls) & valid).any(axis=2)


def footprint_edge(plane, supported):
    edge = np.zeros(plane.shape, bool)
    for axis in (0, 1):
        p, s, e = [np.swapaxes(a, 0, axis) for a in (plane, supported, edge)]
        e[:-1] |= p[:-1] & ~p[1:] & s[1:]
        e[1:] |= p[1:] & ~p[:-1] & s[:-1]
    return edge


def road_topology(plane, reference):
    labels, n = ndi.label(plane)
    sizes = np.bincount(labels.ravel())[1:]
    retained = plane & reference
    rp = ((reference[1:] & reference[:-1]).sum() +
          (reference[:, 1:] & reference[:, :-1]).sum())
    kept = (retained[1:] & retained[:-1]).sum() + (retained[:, 1:] & retained[:, :-1]).sum()
    return {"components_4": n, "largest_component_columns": int(sizes.max(initial=0)),
            "reference_4_neighbor_edges_retained": rate(kept, rp)}


def describe_mask(mask, step, origin):
    indices = np.argwhere(mask)
    out = {"count": len(indices), "bounds_half_open_xyz": None, "bounds_m_xyz": None,
           "first_indices_xyz": indices[:8].tolist()}
    if indices.size:
        low, high = indices.min(axis=0), indices.max(axis=0)+1
        out["bounds_half_open_xyz"] = [low.tolist(), high.tolist()]
        out["bounds_m_xyz"] = [(np.asarray(origin)+a*np.asarray(step)).tolist() for a in (low, high)]
    return out
