"""Measure road routes and close verified road edges in the exported mesh."""
from heapq import heappop, heappush

import numpy as np

from road_repair_geometry import PIXEL_M


def joined_road(roads):
    # Rows increase toward -X. Each added tile contributes only its forward half.
    return np.concatenate([*(r[:128] for r in reversed(roads[1:])), roads[0]])


def snap(road, point, tolerance=2):
    row, col = point
    choices = []
    for rr in range(max(0, row - tolerance), min(road.shape[0], row + tolerance + 1)):
        for cc in range(max(0, col - tolerance), min(road.shape[1], col + tolerance + 1)):
            distance = (rr - row) ** 2 + (cc - col) ** 2
            if distance <= tolerance ** 2 and np.isfinite(road[rr, cc]):
                choices.append((distance, rr, cc))
    return min(choices)[1:] if choices else None


def paths(road, start, goal=None, max_rise=.35):
    distances = {start: 0.}
    parents = {}
    pending = [(0., start)]
    while pending:
        distance, node = heappop(pending)
        if distance != distances[node]:
            continue
        if node == goal:
            break
        r, c = node
        for rr, cc in ((r-1, c), (r+1, c), (r, c-1), (r, c+1)):
            if not (0 <= rr < road.shape[0] and 0 <= cc < road.shape[1]):
                continue
            rise = road[rr, cc] - road[r, c]
            if not np.isfinite(rise) or abs(rise) > max_rise:
                continue
            following = (rr, cc)
            cost = distance + float(np.hypot(PIXEL_M, rise))
            if cost < distances.get(following, float("inf")):
                distances[following] = cost
                parents[following] = node
                heappush(pending, (cost, following))
    return distances, parents


def score_endpoints(road, pairs):
    results = []
    for pair in pairs:
        start, end = (snap(road, tuple(pair[k])) for k in ("start", "end"))
        distance = None
        if start is not None and end is not None:
            distance = paths(road, start, end)[0].get(end)
        expected = pair["connected"]
        matched = start is not None and end is not None
        status = ("unmatched" if not matched else "false_connection" if not expected and distance is not None
                  else "broken" if expected and distance is None else "correct")
        reference = pair.get("reference_length_m")
        results.append({**pair, "matched": matched, "status": status, "length_m": distance,
                        "length_error_m": abs(distance - reference)
                        if distance is not None and reference is not None else None})
    return results


def route(road, original_start=None):
    rows = road.shape[0] - 256
    if original_start is None:
        original_start = (255, 128)
    r, c = original_start
    valid = np.argwhere(np.isfinite(road[rows:]))
    if not len(valid):
        return np.empty((0, 3)), None
    r, c = map(int, valid[np.argmin(np.square(valid - (r, c)).sum(axis=1))])
    start = (r + rows, c)
    distances, parents = paths(road, start)
    finish = min(distances, key=lambda point: (point[0], distances[point]))
    points = [finish]
    while points[-1] != start:
        points.append(parents[points[-1]])
    points = np.asarray(points[::-1])
    world = np.stack(((road.shape[0] - points[:, 0]) * PIXEL_M,
                      -32 + points[:, 1] * PIXEL_M, road[tuple(points.T)]), axis=1)
    return world, float(world[-1, 0])


def mesh_arrays(layout, roads=()):
    """Flatten native layout arrays and bridge matching surface edges, preserving vertex indices."""
    vertex_parts, color_parts, face_parts, road_flags = [], [], [], []
    offset = 0
    for obj in layout["objs"]:
        vertices = np.asarray(obj["vertices"])
        transform = obj.get("transform")
        if transform is not None and not np.allclose(transform, np.eye(4)):
            raise ValueError("PrITTI layout contains non-world-space vertices")
        faces = np.asarray(obj["faces"], dtype=np.int64).reshape(-1, 3)
        labels = obj.get("vertex_labels")
        if obj["name"] == "road":
            road = np.ones(len(vertices), dtype=bool)
        elif obj["name"] == "ground" and labels is not None:
            road = np.asarray(labels).reshape(-1) == 4
        else:
            road = np.zeros(len(vertices), dtype=bool)
        vertex_parts.append(vertices)
        face_parts.append(faces + offset)
        color_parts.append(np.asarray(obj["vertex_colors"]))
        road_flags.append(road)
        offset += len(vertices)
    vertices, colors, faces, road = map(np.concatenate, (vertex_parts, color_parts, face_parts, road_flags))
    bridges = []
    if len(roads) < 2 or not len(faces):
        return vertices, colors, faces, [0] * max(0, len(roads) - 1)
    surface = faces[road[faces].all(axis=1)]
    triangles = vertices[surface]
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    surface = surface[np.abs(normal[:, 2]) > .35 * np.linalg.norm(normal, axis=1)]
    surface_edges = {tuple(sorted((int(a), int(b)))) for face in surface for a, b in zip(face, np.roll(face, 1))}

    def edge(x, heights):
        selected = {}
        for vertex in np.flatnonzero(road & np.isclose(vertices[:, 0], x, atol=1e-5, rtol=0)):
            _, y, z = vertices[vertex]
            col = round((y + 32) / PIXEL_M)
            if 0 <= col < len(heights) and abs(z - heights[col]) <= .025:
                selected.setdefault(col, []).append(int(vertex))
        return selected

    def adjacent(edge_vertices, col):
        return next(((a, b) for a in edge_vertices[col] for b in edge_vertices[col + 1]
                     if tuple(sorted((a, b))) in surface_edges), None)

    counts = []
    for idx, (old, new) in enumerate(zip(roads, roads[1:])):
        x = 64 + 32 * idx
        old_edge, new_edge = edge(x, old[0]), edge(x + PIXEL_M, new[127])
        shared = old_edge.keys() & new_edge.keys()
        before = len(bridges)
        for col in sorted(shared):
            if col + 1 not in shared or np.any(np.abs(old[0, col:col + 2] - new[127, col:col + 2]) > .35):
                continue
            left, right = adjacent(old_edge, col), adjacent(new_edge, col)
            if left is not None and right is not None:
                a, d = left
                b, c = right
                bridges.extend(((a, b, c), (a, c, d)))
        counts.append(len(bridges) - before)
    if bridges:
        faces = np.vstack((faces, bridges))
    return vertices, colors, faces, counts


def export_mesh(path, layout, roads=()):
    vertices, colors, faces, counts = mesh_arrays(layout, roads)
    vertex_data = np.empty(len(vertices), dtype=[("xyz", "<f8", 3), ("rgb", "u1", 3)])
    vertex_data["xyz"] = vertices
    vertex_data["rgb"] = np.rint(np.clip(colors, 0., 1.) * 255).astype(np.uint8)
    face_data = np.empty(len(faces), dtype=[("size", "u1"), ("indices", "<i4", 3)])
    face_data["size"], face_data["indices"] = 3, faces
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(vertices)}\nproperty double x\nproperty double y\nproperty double z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n"
    )
    pending = path.with_suffix(".tmp")
    with pending.open("wb") as stream:
        stream.write(header.encode("ascii"))
        vertex_data.tofile(stream)
        face_data.tofile(stream)
    pending.replace(path)
    return counts
