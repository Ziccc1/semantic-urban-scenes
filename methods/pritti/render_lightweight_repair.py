"""Verify and render a step-one PrITTI U-Net repair with matched mesh cameras."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.font_manager import fontManager
import numpy as np

PALETTE = np.array([[.72, .69, .63], [.72, .79, .67], [.88, .84, .76],
                    [.82, .74, .66], [.20, .45, .55]])


def objects(path):
    return np.load(path, allow_pickle=True).item()["objs"]


def road_faces(meshes):
    surface = set()
    for mesh in meshes:
        if mesh["name"] != "ground":
            continue
        xyz = mesh["vertices"]
        faces = np.asarray(mesh["faces"], dtype=int).reshape(-1, 3)
        triangles = xyz[faces[(mesh["vertex_labels"].ravel()[faces] == 4).all(axis=1)]]
        xy_area = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])[:, 2]
        top = {}
        for x, y, z in xyz:
            top[x, y] = min(top.get((x, y), np.inf), z)
        surface.update(tuple(sorted(map(tuple, tri))) for tri in triangles[np.abs(xy_area) > 1e-9]
                       if all(z == top[x, y] for x, y, z in tri))
    return surface


def crossing_faces(faces):
    return sum(int(min(v[0] for v in tri) <= 64 and max(v[0] for v in tri) >= 64.25) for tri in faces)


def project(meshes, center, camera, projection):
    parts, shades = [], []
    for mesh in meshes:
        transform = mesh["transform"]
        vertices = mesh["vertices"] @ transform[:3, :3].T + transform[:3, 3]
        vertices[:, 2] *= -1  # PrITTI uses down-positive Z.
        faces = np.asarray(mesh["faces"], dtype=int).reshape(-1, 3)
        triangles = vertices[faces]
        relative = triangles - center
        lo, hi = relative.min(axis=1), relative.max(axis=1)
        nearby = (lo[:, 0] <= 9) & (hi[:, 0] >= -9) & (lo[:, 1] <= 9) & (hi[:, 1] >= -9)
        triangles, faces = relative[nearby], faces[nearby]
        if not len(triangles):
            continue
        normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
        if mesh["name"] == "ground":
            keep = np.abs(normal[:, 2]) > .35
            colors = PALETTE[mesh["vertex_labels"].ravel()[faces[keep]]].mean(axis=1)
        else:
            keep = np.ones(len(triangles), dtype=bool)
            colors = .36 * mesh["vertex_colors"][faces].mean(axis=1) + .64 * np.array([.68, .72, .70])
        light = .79 + .21 * np.abs(normal[keep] @ np.array([-.26, -.33, .906]))
        parts.append(triangles[keep])
        shades.append(colors * light[:, None])
    xyz, colors = np.concatenate(parts), np.concatenate(shades)
    order = np.argsort((xyz @ camera).mean(axis=1))
    return xyz[order] @ projection, colors[order].clip(0, 1)


def render(first, repaired, center, record, path):
    font = Path("C:/Windows/Fonts/msyh.ttc")
    chinese = font.is_file()
    if chinese:
        fontManager.addfont(font)
        plt.rcParams["font.family"] = "Microsoft YaHei"
    scene = Path(record["sample"]).name
    figure = plt.figure(figsize=(12, 8.5), facecolor="#f7f8f5")
    grid = figure.add_gridspec(2, 2, height_ratios=(1.15, 1), left=.06, right=.94, top=.80,
                               bottom=.13, wspace=.04, hspace=.075)
    figure.text(.06, .945, f"{scene} 帧的道路接缝修复" if chinese else f"Road seam repair · Scene {scene}",
                fontsize=26, weight="bold", color="#162c32")
    figure.text(.06, .898, "PrITTI 单步 +X 扩展 · 同一首次输出、同一相机、同一比例" if chinese else
                "PrITTI single +X step · Same first output, camera and scale", fontsize=12, color="#4e6366")
    titles = ("首次扩展输出", "采用自训 U-Net 后") if chinese else ("First extension", "After U-Net")
    rows = ("斜视网格", "同位置俯视网格") if chinese else ("Oblique view", "Top view of the same mesh")
    for col, (meshes, key) in enumerate(((first, "first"), (repaired, "final"))):
        stats = record[key]
        missing, gap = stats["missing_columns"], stats["longest_missing_run_m"]
        caption = (f"缺失 {missing} 列   ·   最长缺口 {gap:.2f} m" if chinese else
                   f"{missing} missing columns   ·   Longest gap {gap:.2f} m")
        figure.text(.06 + col * .45, .851, titles[col], fontsize=15, weight="bold", color="#162c32")
        figure.text(.06 + col * .45, .821, caption, fontsize=10, color="#4e6366")
        for row, camera in enumerate((np.array([-.25, -.47, .845]), np.array([0., 0., 1.]))):
            camera /= np.linalg.norm(camera)
            right = np.cross([0., 0., 1.], camera) if row == 0 else np.array([1., 0., 0.])
            right /= np.linalg.norm(right)
            triangles, colors = project(meshes, center, camera, np.column_stack((right, np.cross(camera, right))))
            ax = figure.add_subplot(grid[row, col], facecolor="#e8eeea")
            ax.add_collection(PolyCollection(triangles, facecolors=colors, edgecolors="none", antialiased=False))
            ax.set(xlim=(-5, 5), ylim=(-3.1, 3.1) if row == 0 else (-2.65, 2.65), aspect="equal")
            if row == 1:
                ax.axvline(64.125 - center[0], color="#a95031", dashes=(4, 4), linewidth=1)
            ax.text(.025, .93, rows[row], transform=ax.transAxes, va="top", fontsize=9, color="#203739",
                    bbox=dict(facecolor="#f7f8f5", alpha=.91, edgecolor="none", pad=3))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#c6d2ca")
    figure.text(.06, .082, "蓝灰色为道路。橙色虚线标示两个网格块的分界。" if chinese else
                "Blue-gray marks the road. The dashed line marks the block boundary.", fontsize=10, color="#41575b")
    figure.text(.06, .055, "图中展示局部网格。缺失列与最长缺口按整条接缝统计。" if chinese else
                "The view shows a local crop. The metrics cover the full seam.", fontsize=9, color="#5b6d70")
    figure.savefig(path, dpi=170)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--center-y", type=float, required=True, help="World Y of the close-up")
    args = parser.parse_args()
    step = args.run / "visualizations/seed_0/scene_0_step_1"
    record = json.loads((step / "record.json").read_text(encoding="utf-8"))
    if record["selected"] != "unet":
        parser.error("The scene did not adopt U-Net")
    first = objects(step / "candidates/first/layout.npy")
    repaired = objects(step / "layout.npy")
    exported = objects(args.run / "layout_cache/layout_0.npy")
    with np.load(step / "candidates/first/evidence.npz") as initial, np.load(step / "road.npz") as final:
        before, after = initial["candidate"][-1], final["adopted"]
    rows, cols = np.where(np.isfinite(after) & ~np.isfinite(before))
    edited = {(96 - .25 * r, -32 + .25 * c, float(after[r, c])) for r, c in zip(rows, cols)}
    vertices = {tuple(p) for mesh in exported if mesh["name"] == "road" for p in mesh["vertices"]}
    if edited - vertices or len(edited) != record["lightweight"]["added_cells"]:
        raise ValueError("The exported road mesh is missing edited raster positions")
    base_faces, result_faces = map(road_faces, (first, repaired))
    n_faces = sum(any(vertex in edited for vertex in tri) for tri in result_faces - base_faces)
    summary = {"frame": Path(record["sample"]).name, "diffusion_calls": record["calls"],
               "first": record["first"], "final": record["final"],
               "new_raster_cells_in_exported_road_mesh": len(edited),
               "new_cells_at_first_generated_row": int((rows == 127).sum()),
               "new_road_surface_triangles_touching_edited_cells": n_faces,
               "triangles_joining_two_blocks_before": crossing_faces(base_faces),
               "triangles_joining_two_blocks_after": crossing_faces(result_faces)}
    out = args.run / "mesh-verification"
    out.mkdir(exist_ok=True)
    y = args.center_y
    near = np.abs(-32 + .25 * cols - y) <= 5
    z = float(np.median(after[rows[near], cols[near]] if near.any() else after[rows, cols]))
    render(first, repaired, np.array([64.3, y, -z]), record, out / f"{summary['frame']}-3d-comparison.png")
    (out / "verification.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
