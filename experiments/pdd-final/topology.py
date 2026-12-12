"""Metric endpoint matching and SSD-style four-neighbor paths."""

from collections import deque

import numpy as np
from scipy import ndimage as ndi

NEIGHBORS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def search(mask, start, end):
    pending = deque([start])
    previous = {start: None}
    while pending:
        cell = pending.popleft()
        if cell == end:
            path = []
            while cell is not None:
                path.append(cell)
                cell = previous[cell]
            return path[::-1]
        for dx, dy in NEIGHBORS:
            nxt = cell[0] + dx, cell[1] + dy
            if (0 <= nxt[0] < mask.shape[0] and 0 <= nxt[1] < mask.shape[1]
                    and mask[nxt] and nxt not in previous):
                previous[nxt] = cell
                pending.append(nxt)
    return []


def reaches_height(road, start, end):
    if road.shape[2] == 1:
        return True
    pending = deque((*start, int(z)) for z in np.flatnonzero(road[start]))
    seen = set(pending)
    while pending:
        x, y, z = pending.popleft()
        if (x, y) == end:
            return True
        for dx, dy in NEIGHBORS:
            xx, yy = x+dx, y+dy
            if not (0 <= xx < road.shape[0] and 0 <= yy < road.shape[1]):
                continue
            for zz in range(max(z-1, 0), min(z+2, road.shape[2])):
                nxt = xx, yy, zz
                if road[nxt] and nxt not in seen:
                    seen.add(nxt)
                    pending.append(nxt)
    return False


def path_result(road, valid, points, bounds, origin, step, radius=0.8):
    """Road and validity use XYZ; endpoints and bounds use physical XY."""
    step = np.asarray(step[:2])
    if not np.isclose(step[0], step[1]):
        raise ValueError("Unit-step BFS requires square XY cells")
    origin = np.asarray(origin[:2])
    centers = [origin[i]+(np.arange(road.shape[i])+0.5)*step[i] for i in range(2)]
    lo, hi = np.asarray(bounds)[[0, 2]], np.asarray(bounds)[[1, 3]]
    indices = [(int(np.searchsorted(c, a)), int(np.searchsorted(c, b))) for c, a, b in zip(centers, lo, hi)]
    slices = tuple(slice(a, b) for a, b in indices)
    offset = np.array([a for a, _ in indices])
    rv = (road & valid)[slices]
    known = valid[slices].any(axis=2)
    surface = rv.any(axis=2)
    candidates = np.argwhere(surface)
    unknown = np.argwhere(~known)
    def nearest(coords, point):
        if not len(coords):
            return None, None
        distances = np.linalg.norm(origin+(coords+offset+0.5)*step-point, axis=1)
        i = int(distances.argmin())
        return (tuple(map(int, coords[i])), float(distances[i])) if distances[i] <= radius+1e-8 else (None, None)
    matched = [nearest(candidates, point) for point in points]
    cells, distances = zip(*matched)
    ret = {"matched_indices_xy": [(np.asarray(p)+offset).tolist() if p is not None else None for p in cells],
           "match_distance_m": distances, "length_m": None, "path_xy": []}
    if None in cells:
        ambiguous = any(c is None and nearest(unknown, p)[0] is not None for c, p in zip(cells, points))
        return {**ret, "status": "unknown_endpoint" if ambiguous else "unmatched"}
    a, b = cells
    if a == b:
        return {**ret, "status": "endpoint_collision"}
    path = search(surface, a, b)
    if not path:
        ambiguous = bool((~known).any() and search(surface | ~known, a, b))
        return {**ret, "status": "unknown_path" if ambiguous else "disconnected"}
    grid = np.asarray(path)
    # A vertical road run is one tier. Multiple distinct runs separated by
    # two empty layers can make a projected turn ambiguous.
    stacks = rv[tuple(grid.T)]
    layered = any(len(z) > 1 and (np.diff(z) >= 3).any()
                  for z in map(np.flatnonzero, stacks))
    ret["path_xy"] = (grid+offset).tolist()
    if layered or not reaches_height(rv, a, b):
        return {**ret, "status": "vertical_review"}
    return {**ret, "status": "connected", "length_m": float((len(path)-1)*step[0])}


def components(road, valid):
    labels, count = ndi.label((road & valid).any(axis=2))
    sizes = np.bincount(labels.ravel())[1:]
    n = int(sizes.sum())
    largest = int(sizes.max(initial=0))
    return {"components": count, "road_columns": n, "largest_columns": largest,
            "largest_fraction": largest/n if n else None}
