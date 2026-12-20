"""Render an existing before/after PLY pair in PrITTI's saved semantic colors."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import findfont, FontProperties
import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageFont


def linear_color(colors):
    return np.where(colors <= .04045, colors / 12.92, ((colors + .055) / 1.055) ** 2.4)


def added_road_vertices(step):
    with np.load(step / "candidates/first/evidence.npz") as first, np.load(step / "road.npz") as final:
        before, after = first["candidate"][-1], final["adopted"]
    rows, cols = np.where(np.isfinite(after) & ~np.isfinite(before))
    vertices = np.column_stack((96 - .25 * rows, -32 + .25 * cols, after[rows, cols]))
    return set(map(tuple, vertices.astype(np.float32)))


def load_mesh(path, flat_colors=False, light=None, highlighted=None):
    mesh = o3d.io.read_triangle_mesh(str(path))
    if not mesh.has_triangles() or not mesh.has_vertex_colors():
        raise ValueError(f"Expected a colored triangle mesh at {path}")
    # The exported palette is sRGB, while Filament takes linear vertex colors.
    colors = np.asarray(mesh.vertex_colors)
    linear = linear_color(colors)
    if flat_colors:
        # Use a saved semantic color per face to keep class edges crisp.
        faces = np.asarray(mesh.triangles)
        corners = colors[faces]
        use_second = (corners[:, 1] == corners[:, 2]).all(axis=1)
        face_colors = linear[faces[np.arange(len(faces)), use_second.astype(int)]]
        vertices = np.asarray(mesh.vertices)
        triangles = vertices[faces]
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        if highlighted is not None:
            changed = np.array([tuple(vertex) in highlighted for vertex in vertices.astype(np.float32)])
            road = (np.rint(corners * 255) == [128, 64, 128]).all(axis=(1, 2))
            mark = changed[faces].any(axis=1) & road & (np.abs(normals[:, 2]) > 1e-9)
            if not mark.any():
                raise ValueError("No added road faces matched the exported mesh")
            face_colors[mark] = linear_color(np.array([1., .57, .11]))
            print(f"Marked {int(mark.sum())} road surface triangles", flush=True)
        if light is not None:
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
            face_colors *= (.60 + .40 * np.abs(normals @ light))[:, None]
        xyz = triangles.reshape(-1, 3)
        mesh.vertices = o3d.utility.Vector3dVector(xyz)
        mesh.triangles = o3d.utility.Vector3iVector(np.arange(len(xyz)).reshape(-1, 3))
        linear = np.repeat(face_colors, 3, axis=0)
    mesh.vertex_colors = o3d.utility.Vector3dVector(linear)
    return mesh


def capture(renderer, mesh, target, eye, fov):
    renderer.scene.clear_geometry()
    material = o3d.visualization.rendering.MaterialRecord()
    material.shader = "defaultUnlit"
    renderer.scene.add_geometry("PrITTI layout", mesh, material)
    renderer.setup_camera(fov, target, eye, [0., 0., -1.], .1, 500.)
    return np.array(renderer.render_to_image())


def save_pair(frames, output, full=False, mark_stats=None, labels=None):
    height, width = frames[0].shape[:2]
    canvas = Image.new("RGB", (2 * width + 128, height + 244), "#f2f4f7")
    draw = ImageDraw.Draw(canvas)
    yahei = Path("/mnt/c/Windows/Fonts/msyh.ttc")
    chinese = yahei.is_file()
    regular = str(yahei) if chinese else findfont(FontProperties(family="DejaVu Sans"))
    bold = str(yahei) if chinese else findfont(FontProperties(family="DejaVu Sans", weight="bold"))
    if full:
        headline = "PrITTI 完整街区三维对照" if chinese else "PrITTI · Full 3D scene"
    else:
        headline = "道路接缝高清对照" if chinese else "PrITTI road seam · Native-resolution views"
    draw.text((44, 30), headline, font=ImageFont.truetype(bold, 70), fill="#182839")
    title = ("首次扩展", "自训 U-Net 修复后") if chinese else ("First extension", "After U-Net")
    if mark_stats:
        first, final = mark_stats
        title = ((f"首次扩展 · 缺失 {first} 列", f"U-Net 修复后 · 缺失 {final} 列 · 橙色为新增道路面")
                 if chinese else (f"First extension · {first} missing columns",
                                  f"After U-Net · {final} missing columns · Amber marks new road faces"))
    for position, frame, label in zip((44, 84 + width), frames, labels or title):
        draw.text((position, 147), label, font=ImageFont.truetype(regular, 45), fill="#182839")
        canvas.paste(Image.fromarray(frame), (position, 210))
    canvas.save(output)


def save_full_scene(renderer, meshes, target, eye, output, mark_stats=None, labels=None):
    if mark_stats:
        # Pick the full-scene viewing angle that exposes the most of the actual changed surface.
        angles = [(-38., -34., -155.), (38., -34., -155.), (38., 34., -155.), (-38., 34., -155.)]

        def changed_pixels(candidate_eye):
            annotated = capture(renderer, meshes[1], target, candidate_eye, 52.)
            plain = capture(renderer, meshes[2], target, candidate_eye, 52.)
            return (np.abs(annotated.astype(np.int16) - plain) > 40).any(axis=2)

        options = [(target + np.array(angle), changed_pixels(target + np.array(angle))) for angle in angles]
        eye, highlighted = max(options, key=lambda option: np.count_nonzero(option[1]))
    frames, visible = [], None
    for mesh in meshes[:2]:
        frames.append(capture(renderer, mesh, target, eye, 52.))
        mask = np.asarray(renderer.render_to_depth_image()) < 1
        visible = mask.copy() if visible is None else visible | mask
    rows, cols = np.where(visible)
    height, width = visible.shape
    if (not len(rows) or rows.min() == 0 or rows.max() == height - 1
            or cols.min() == 0 or cols.max() == width - 1):
        raise RuntimeError("The full-scene camera produced an empty or clipped mesh")
    margin = 84
    area = np.s_[max(0, rows.min() - margin):rows.max() + margin + 1,
                 max(0, cols.min() - margin):cols.max() + margin + 1]
    frames = [frame[area] for frame in frames]
    if mark_stats:
        from scipy.ndimage import binary_dilation, find_objects, label

        marks = binary_dilation(highlighted[area], iterations=14)
        regions = [bounds for bounds in find_objects(label(marks)[0])
                   if np.count_nonzero(highlighted[area][bounds]) >= 10]
        print(f"Visible new road pixels: {np.count_nonzero(highlighted)}", flush=True)
        for index, frame in enumerate(frames):
            canvas = Image.fromarray(frame)
            draw = ImageDraw.Draw(canvas)
            for y, x in regions:
                box = (x.start - 12, y.start - 12, x.stop + 12, y.stop + 12)
                draw.rounded_rectangle(box, radius=12, outline="#fffffe", width=10)
                draw.rounded_rectangle(box, radius=12, outline="#c96620", width=5)
            frames[index] = np.asarray(canvas)
    else:
        Image.fromarray(frames[1]).save(output.with_name(f"{output.stem}-after.png"))
    save_pair(frames, output, full=True, mark_stats=mark_stats, labels=labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--center-y", type=float)
    view = parser.add_mutually_exclusive_group()
    view.add_argument("--detail", action="store_true", help="Export two native-resolution seam close-ups")
    view.add_argument("--full", action="store_true", help="Export the full scene at native resolution")
    parser.add_argument("--mark-road", type=Path, help="Use the first-step evidence directory to color new road faces")
    parser.add_argument("--labels", nargs=2, metavar=("BEFORE", "AFTER"))
    args = parser.parse_args()
    if args.center_y is None and not args.full:
        parser.error("--center-y is required for seam close-ups")
    if args.mark_road and not args.full:
        parser.error("--mark-road requires --full")
    light = np.array([-.28, -.34, -.90])
    light /= np.linalg.norm(light)
    meshes = [load_mesh(path, flat_colors=args.detail or args.full, light=light if args.full else None)
              for path in (args.before, args.after)]
    mark_stats = None
    if args.mark_road:
        record = json.loads((args.mark_road / "record.json").read_text(encoding="utf-8"))
        mark_stats = (record["first"]["missing_columns"], record["final"]["missing_columns"])
        marked = load_mesh(args.after, flat_colors=True, light=light, highlighted=added_road_vertices(args.mark_road))
        meshes.insert(1, marked)
    size = (2800, 1900) if args.full else (1800, 1260) if args.detail else (1024, 720)
    renderer = o3d.visualization.rendering.OffscreenRenderer(*size)
    renderer.scene.set_background([.95, .96, .97, 1.])
    full = np.array([48., 0., 0.])
    full_eye = full + np.array([-65., -52., -114.])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.full:
        renderer.scene.view.set_antialiasing(False, False)
        save_full_scene(renderer, meshes, full, full_eye, args.output, mark_stats=mark_stats, labels=args.labels)
        return
    close = np.array([64.5, args.center_y, 1.85])
    if args.detail:
        renderer.scene.view.set_antialiasing(False, False)
        save_pair([capture(renderer, mesh, close, close + np.array([-2.8, -2., -13.]), 25.)
                   for mesh in meshes], args.output, labels=args.labels)
        return
    views = ((full, full_eye, 52.),
             (close, close + np.array([-2.8, -2., -13.]), 25.))
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), facecolor="#f2f4f7", layout="constrained")
    for row, (target, eye, fov) in enumerate(views):
        for col, mesh in enumerate(meshes):
            ax = axes[row, col]
            ax.imshow(capture(renderer, mesh, target, eye, fov))
            ax.set_axis_off()
            viewpoint = "Full scene" if row == 0 else "Road seam close-up"
            method = "Before" if col == 0 else "After U-Net"
            ax.set_title(f"{method} · {viewpoint}", loc="left", fontsize=13)
    fig.suptitle("PrITTI · Before and after in the original semantic colors", fontsize=19)
    fig.savefig(args.output, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
