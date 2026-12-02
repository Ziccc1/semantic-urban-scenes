"""Render six adopted PrITTI layouts with a shared orthographic camera."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import numpy as np


def projected_faces(path, camera, projection):
    meshes = np.load(path, allow_pickle=True).item()["objs"]
    positions, colors = [], []
    for mesh in meshes:
        vertices = np.asarray(mesh["vertices"])
        faces = np.asarray(mesh["faces"], dtype=int).reshape(-1, 3)
        if not len(faces):
            continue
        transform = mesh["transform"]
        world = vertices @ transform[:3, :3].T + transform[:3, 3]
        tri = world[faces]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
        # Suppress extrusion walls on ground classes in the comparative preview.
        keep = (np.abs(normal[:, 2]) > 0.35 if mesh["name"] in
                {"road", "ground", "terrain", "sidewalk", "parking"} else np.ones(len(faces), bool))
        positions.append(tri[keep])
        shade = 0.7 + 0.3 * np.abs(normal[keep] @ camera)
        colors.append(np.asarray(mesh["vertex_colors"])[faces[keep]].mean(axis=1) * shade[:, None])
    triangles = np.concatenate(positions)
    order = np.argsort((triangles @ camera).mean(axis=1))
    return (triangles @ projection)[order], np.concatenate(colors)[order].clip(0, 1)


def main():
    root = Path(sys.argv[1])
    camera = np.array([0.43, -0.42, 0.8])
    camera /= np.linalg.norm(camera)
    right = np.cross([0, 0, 1], camera)
    right /= np.linalg.norm(right)
    projection = np.column_stack([right, np.cross(camera, right)])
    views = []
    for strategy in "ABC":
        for step in (1, 2):
            path = root / strategy / f"visualizations/seed_0/scene_0_step_{step}/layout.npy"
            views.append(projected_faces(path, camera, projection))
    low = np.min([v.min(axis=(0, 1)) for v, _ in views], axis=0)
    high = np.max([v.max(axis=(0, 1)) for v, _ in views], axis=0)
    fig, axes = plt.subplots(3, 2, figsize=(11, 12), layout="constrained")
    labels = ["A | Direct", "B | Full resampling", "C | Local inpainting"]
    for idx, (ax, (tri, colors)) in enumerate(zip(axes.flat, views)):
        ax.add_collection(PolyCollection(tri, facecolors=colors, edgecolors="none", antialiased=False))
        ax.set(xlim=(low[0]-2, high[0]+2), ylim=(low[1]-2, high[1]+2),
               title=f"{labels[idx // 2]} - step {idx % 2 + 1}")
        ax.set_aspect("equal")
        ax.axis("off")
    fig.suptitle("PrITTI: two-step expansion (fixed camera and scale)")
    fig.savefig(root / "abc_3d_comparison.png", dpi=150, facecolor="#f4f6f8")


if __name__ == "__main__":
    main()
