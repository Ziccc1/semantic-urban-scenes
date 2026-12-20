"""Export full-scene 3D geometry and an aligned view of the extrapolation."""

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageFont

from render_pritti_mesh_preview import capture, linear_color, load_mesh


def export_layout(layout_path, output):
    mesh = o3d.geometry.TriangleMesh()
    for obj in np.load(layout_path, allow_pickle=True).item()["objs"]:
        faces = np.asarray(obj["faces"])
        if not len(faces):
            continue
        transform = obj["transform"]
        vertices = obj["vertices"] @ transform[:3, :3].T + transform[:3, 3]
        part = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices),
                                         o3d.utility.Vector3iVector(faces))
        part.vertex_colors = o3d.utility.Vector3dVector(obj["vertex_colors"])
        mesh += part
    mesh.compute_vertex_normals()
    if not mesh.has_triangles() or not o3d.io.write_triangle_mesh(str(output), mesh):
        raise RuntimeError(f"Could not export complete layout to {output}")
    mesh.vertex_colors = o3d.utility.Vector3dVector(linear_color(np.asarray(mesh.vertex_colors)))
    return mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--shaded", action="store_true", help="Shade triangle faces to expose height and depth")
    parser.add_argument("--reference-mesh", type=Path, help="Compare the result to a previous full extrapolation")
    args = parser.parse_args()
    initial_path = args.reference_mesh or args.run / "visualizations/seed_0/initial_0.ply"
    final_path = args.run / "full-extrapolation.ply"
    final = export_layout(args.run / "layout_cache/layout_0.npy", final_path)
    light = np.array([-.28, -.38, -.88])
    light /= np.linalg.norm(light)
    initial = load_mesh(initial_path, flat_colors=args.shaded, light=light if args.shaded else None)
    if args.shaded:
        final = load_mesh(final_path, flat_colors=True, light=light)
    final_bounds = final.get_axis_aligned_bounding_box()
    initial_bounds = initial.get_axis_aligned_bounding_box()
    bounds = o3d.geometry.AxisAlignedBoundingBox(np.minimum(initial_bounds.min_bound, final_bounds.min_bound),
                                                  np.maximum(initial_bounds.max_bound, final_bounds.max_bound))
    target = bounds.get_center()
    length = final_bounds.get_extent()[0]
    width, height = 2000, 950
    header = 58
    fov = 48.
    look = np.array([.12, .63, 1.12]) if args.shaded else np.array([.18, .30, 1.12])
    look /= np.linalg.norm(look)
    side = np.cross(look, [0., 0., -1.])
    side /= np.linalg.norm(side)
    up = np.cross(side, look)
    corners = np.asarray(bounds.get_box_points()) - target
    half_fov = np.tan(np.deg2rad(fov / 2)) * .86
    fit = np.maximum(np.abs(corners @ side) / (half_fov * width / height),
                     np.abs(corners @ up) / half_fov)
    eye = target - look * np.max(fit - corners @ look)
    renderer = o3d.visualization.rendering.OffscreenRenderer(width, height)
    renderer.scene.set_background([.95, .96, .97, 1.])
    canvas = Image.new("RGB", (width, 2 * (height + header)), "#f2f4f6")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("DejaVuSans.ttf", 27)
    titles = ("Baseline extrapolation", "Road-gated extrapolation") if args.reference_mesh else (
        "Original scene", "After extrapolation")
    for index, (mesh, label) in enumerate(zip((initial, final), titles)):
        frame = capture(renderer, mesh, target, eye, fov)
        offset = index * (height + header)
        draw.text((24, offset + 12), label, font=font, fill="#172c3d")
        canvas.paste(Image.fromarray(frame), (0, offset + header))
    suffix = "-shaded" if args.shaded else ""
    name = "baseline-vs-gated" if args.reference_mesh else "full-extrapolation-comparison"
    canvas.save(args.run / f"{name}{suffix}.png")
    print(f"Exported {len(final.triangles)} triangles, {length:.1f} m in X")


if __name__ == "__main__":
    main()
