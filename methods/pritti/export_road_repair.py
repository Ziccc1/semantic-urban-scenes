"""Export road-only height correction onto the existing PrITTI mesh."""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

out = Path(sys.argv[1])
diag = out / "visualizations/seed_0"
repair = diag / "height-repair"
with np.load(diag / "seam_rasters_0.npz") as a, np.load(repair / "repaired_rasters.npz") as b:
    delta = b["expanded"][4] - a["expanded"][4]
    old_surface = a["initial"][4, 0]
    new_surface = b["expanded"][4, 127]
objects = np.load(out / "layout_cache/layout_0.npy", allow_pickle=True).item()["objs"]
vertices, updated, colors, faces = [], [], [], []
offset = 0
changed = 0
for obj in objects:
    v = np.asarray(obj["vertices"], dtype=float)
    assert np.allclose(obj["transform"], np.eye(4))
    w = v.copy()
    if obj["name"] == "road":
        ids = np.flatnonzero((v[:, 0] >= 64.25) & (v[:, 0] <= 66))
        r = np.rint((96 - v[ids, 0]) / .25).astype(int)
        c = np.rint((v[ids, 1] + 32) / .25).astype(int)
        assert ((r >= 0) & (r < 256) & (c >= 0) & (c < 256)).all()
        valid = np.isfinite(delta[r, c])
        w[ids[valid], 2] += delta[r[valid], c[valid]]
        changed += np.count_nonzero(w[:, 2] != v[:, 2])
    vertices.append(v)
    updated.append(w)
    colors.append(obj["vertex_colors"])
    faces.append(np.asarray(obj["faces"], dtype=np.int64) + offset)
    offset += len(v)
v, w, rgb, f = map(np.concatenate, (vertices, updated, colors, faces))
assert changed and np.array_equal(v[:, :2], w[:, :2])
# Record the topology gap separately from the height correction.
for obj in objects:
    if obj["name"] == "road":
        x = np.asarray(obj["vertices"])[:, 0]
        road_faces = np.asarray(obj["faces"], dtype=np.int64)
        touches_both = (x[road_faces].min(axis=1) <= 64) & (x[road_faces].max(axis=1) >= 64.25)
        print(f"Road mesh X range {x.min():.2f}–{x.max():.2f} m; crossing triangles: {touches_both.sum()}")
a = np.empty(len(w), dtype=[("xyz","<f8",3),("rgb","u1",3)])
a["xyz"], a["rgb"] = w, np.rint(np.clip(rgb,0,1)*255)
b = np.empty(len(f), dtype=[("n","u1"),("idx","<u4",3)])
b["n"], b["idx"] = 3, f
header = f"ply\nformat binary_little_endian 1.0\nelement vertex {len(w)}\nproperty double x\nproperty double y\nproperty double z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nelement face {len(f)}\nproperty list uchar uint vertex_indices\nend_header\n"
with (repair / "road_repaired.ply").open("wb") as stream:
    stream.write(header.encode("ascii"))
    a.tofile(stream)
    b.tofile(stream)

profile = np.loadtxt(diag / "seam_profile.csv", delimiter=",", skiprows=1)
road_columns = (profile[:, 1] == 5) & (profile[:, 2] == 5)
road_indices = []
offset = 0
for obj in objects:
    size = len(obj["vertices"])
    if obj["name"] == "road":
        road_indices.extend(range(offset, offset + size))
    offset += size
road_indices = np.asarray(road_indices)

def surface_edge(x, heights):
    edge = {}
    for i in road_indices[np.isclose(w[road_indices, 0], x)]:
        col = round((w[i, 1] + 32) / 0.25)
        if 0 <= col < len(road_columns) and road_columns[col]:
            if np.isclose(w[i, 2], heights[col], atol=1e-5):
                edge[col] = i
    return edge

old_edge, new_edge = surface_edge(64, old_surface), surface_edge(64.25, new_surface)
edge_vertices = set(old_edge.values()) | set(new_edge.values())
existing_edges = set()
for triangle in f:
    for i, j in zip(triangle, np.roll(triangle, -1)):
        if i in edge_vertices and j in edge_vertices:
            existing_edges.add(tuple(sorted((i, j))))
bridge = []
for col in sorted(old_edge.keys() & new_edge.keys()):
    if col + 1 not in old_edge or col + 1 not in new_edge:
        continue
    a0, a1 = old_edge[col], old_edge[col + 1]
    b0, b1 = new_edge[col], new_edge[col + 1]
    if (tuple(sorted((a0, a1))) in existing_edges and
            tuple(sorted((b0, b1))) in existing_edges):
        bridge.extend([(a0, b0, b1), (a0, b1, a1)])
if not bridge:
    raise RuntimeError("No eligible road seam segments")
stitched_faces = np.vstack([f, bridge])
stitched = np.empty(len(stitched_faces), dtype=b.dtype)
stitched["n"], stitched["idx"] = 3, stitched_faces
with (repair / "road_stitched.ply").open("wb") as stream:
    stream.write(header.replace(f"element face {len(f)}", f"element face {len(stitched_faces)}").encode("ascii"))
    a.tofile(stream)
    stitched.tofile(stream)
print(f"Added {len(bridge)} triangles across {len(bridge)//2} eligible road segments")

# Use a fixed orthographic camera and exclude distant geometry from the close-up.
seam_y = -12.5
# Show surface faces in the diagnostic image; the PLY retains extrusion walls.
cam = np.array([-.25, -.25, .94])
cam /= np.linalg.norm(cam)
right = np.cross([0,0,1],cam)
right /= np.linalg.norm(right)
up = np.cross(cam,right)
projection = np.column_stack([right,up])
center = np.array([64,seam_y,0])
fig, axes = plt.subplots(1,2,figsize=(12,6),layout="constrained")
for ax, faces_for_view, title in zip(axes, (f, stitched_faces), ("Height correction only","After road mesh stitching")):
    t = w[faces_for_view]
    nearby = ((t[:,:,0].max(1) >= 60) & (t[:,:,0].min(1) <= 68) &
              (t[:,:,1].max(1) >= seam_y-6) & (t[:,:,1].min(1) <= seam_y+6))
    faces_for_view = faces_for_view[nearby]
    t = w[faces_for_view]
    normal = np.cross(t[:,1]-t[:,0], t[:,2]-t[:,0])
    normal /= np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-12)
    surface = np.abs(normal[:, 2]) > 0.35
    t, normal, faces_for_view = t[surface], normal[surface], faces_for_view[surface]
    shade = .63 + .37*np.abs(normal @ cam)
    order = np.argsort((t@cam).mean(axis=1))
    ax.add_collection(PolyCollection(((t-center)@projection)[order],facecolors=(rgb[faces_for_view].mean(axis=1)*shade[:,None])[order],edgecolors="none", antialiased=False))
    line = (np.array([[64,seam_y-6,0.5],[64,seam_y+6,0.5]])-center)@projection
    ax.plot(*line.T,color="#d72d42",linewidth=1,linestyle="--")
    ax.set(xlim=(-6,6),ylim=(-6,6),title=title)
    ax.set_aspect("equal")
    ax.axis("off")
fig.suptitle("PrITTI frame 11227 · road seam at X = 64 m")
fig.savefig(repair / "stitch_comparison.png",dpi=150)
print(f"Changed {changed} road vertices; mesh {len(w)} vertices / {len(b)} triangles")


