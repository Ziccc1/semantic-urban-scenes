"""Export offline previews and case data from the repository's experiment outputs.

Run from any directory with Python, NumPy, and Pillow. The site itself needs
none of these dependencies. The PLY and experiment archives are left intact.
"""

import gzip
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


SITE = Path(__file__).resolve().parent
REPO = SITE.parents[1]
ASSETS = SITE / "assets"
OUTPUTS = REPO / "outputs/pritti-outpaint"
EVIDENCE = REPO / "docs/pritti-evidence/pritti-outpaint"
SEAM = OUTPUTS / "seam-11227"
HEIGHT = SEAM / "visualizations/seed_0/height-repair"
GROUND_COLORS = ([128, 64, 128], [81, 0, 81], [152, 251, 152], [250, 170, 160], [244, 35, 232])
# The PrITTI export uses +Z down. Rotate around X so X=64 remains the seam
# and the display stays right-handed with +Z up.
DISPLAY_AXIS = np.array([1, -1, -1])
MESH_CAMERAS = {
    "street": {"direction": [.34, 1, .39], "center": [52, 5, 2], "width": 125},
    "oblique": {"direction": [.43, .52, .76], "center": [52, 5, 2], "width": 140},
    "top": {"direction": [0, -.001, 1], "center": [52, 5, 0], "width": 134},
    "close": {"direction": [-.25, .25, .94], "center": [64, 12.5, 0], "width": 16},
}


def read_mesh(path):
    binary = path.read_bytes()
    header, payload = binary.split(b"end_header\n", 1)
    fields = [("xyz", "<f8", 3)]
    if b"property double nx" in header:
        fields.append(("normal", "<f8", 3))
    fields.append(("rgb", "u1", 3))
    vertex_count = int(next(line.split()[-1] for line in header.splitlines()
                            if line.startswith(b"element vertex ")))
    vertices = np.frombuffer(payload, dtype=fields, count=vertex_count)
    faces = np.frombuffer(payload, dtype=[("size", "u1"), ("indices", "<u4", 3)],
                          offset=vertices.nbytes)
    if (faces["size"] != 3).any():
        raise ValueError(f"Expected triangular faces in {path}")
    return vertices["xyz"], vertices["rgb"], faces["indices"]


def preview(path, target, *, view_name):
    positions, colors, faces = read_mesh(path)
    positions = positions * DISPLAY_AXIS
    config = MESH_CAMERAS[view_name]
    camera = np.array(config["direction"], dtype=float)
    camera /= np.linalg.norm(camera)
    right = np.cross([0, 0, 1], camera)
    right /= np.linalg.norm(right)
    up = np.cross(camera, right)
    center = np.array(config["center"])
    scale = config["width"]
    close = view_name == "close"
    width, height = (1100, 730) if close else (1400, 900)
    box = (positions - center) @ np.column_stack([right, up])
    screen = (box * [width / scale, -width / scale] + [width / 2, height / 2])
    world = positions[faces]
    normals = np.cross(world[:, 1] - world[:, 0], world[:, 2] - world[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    view = screen[faces]
    visible = ((view.max(axis=1) >= [0, 0]) & (view.min(axis=1) <= [width, height])).all(axis=1)
    ground = np.isin(colors @ [65536, 256, 1], np.array(GROUND_COLORS) @ [65536, 256, 1])
    visible &= ~((ground[faces].all(axis=1) | close) & (np.abs(normals[:, 2]) < .35))
    colors = (colors[faces[visible]].mean(axis=1) *
              (.67 + .33 * np.abs(normals[visible] @ camera))[:, None]).astype("uint8")
    order = np.argsort(((world[visible] - center) @ camera).mean(axis=1))
    canvas = Image.new("RGBA", (width, height))
    draw = ImageDraw.Draw(canvas)
    triangles = view[visible][order].round().astype("int32").reshape(-1, 6).tolist()
    for polygon, color in zip(triangles, colors[order].tolist()):
        draw.polygon(polygon, fill=tuple(color) + (255,))
    marker_y = [-19, -6] if close else [-30, 28]
    seam = np.array([[64, y, .25] for y in marker_y]) * DISPLAY_AXIS
    points = (seam - center) @ np.column_stack([right, up])
    points = points * [width / scale, -width / scale] + [width / 2, height / 2]
    for start in np.arange(0, 1, .055):
        end = min(start + .031, 1)
        segment = [tuple(points[0] + (points[1] - points[0]) * t) for t in (start, end)]
        draw.line(segment, fill="#fa8c94" if close else "#bd3848", width=3)
    canvas.save(ASSETS / target, quality=89)


def crop(source, target, box=None, bound=1300):
    with Image.open(source) as original:
        image = original.convert("RGB")
        if box:
            w, h = image.size
            image = image.crop(tuple(round(value * dimension)
                                     for value, dimension in zip(box, (w, h, w, h))))
        image.thumbnail((bound, bound), Image.Resampling.LANCZOS)
        image.save(ASSETS / target, quality=91)


def export_meshes():
    for state, source in (("original", SEAM / "expanded.ply"),
                          ("height", HEIGHT / "road_repaired.ply"),
                          ("stitched", HEIGHT / "road_stitched.ply")):
        for name in MESH_CAMERAS:
            preview(source, f"11227-upright-{state}-{name}.webp", view_name=name)
        if state != "original":
            (ASSETS / f"11227-{state}.ply.gz").write_bytes(
                gzip.compress(source.read_bytes(), mtime=0))
    centerline = np.load(SEAM / "visualizations/seed_0/centerlines_0.npz")["sampled"]
    crop(SEAM / "replication-centerline.png", "11227-centerline.webp")
    crop(HEIGHT / "road_cross_section.png", "11227-height-profile.webp")
    return centerline.round(4).tolist()


def longest_interval(archive):
    with np.load(archive) as evidence:
        previous, new = evidence["previous"], evidence["candidate"]
    # Same seam rows, threshold, and origin as PrITTI's seam evaluator.
    missing = np.isfinite(previous[4, 0, :]) & ~np.isfinite(new[4, 127, :])
    boundaries = np.flatnonzero(np.diff(np.r_[False, missing, False]))
    runs = list(zip(boundaries[::2], boundaries[1::2]))
    if not runs:
        return None
    start, end = max(runs, key=lambda run: run[1] - run[0])
    return [round(-32 + int(i) * .25, 2) for i in (start, end)]


def export_candidates(samples):
    cases = {}
    images = {"2905": "repair-2905-annotated.png", "2964": "repair-2964-annotated.png",
              "4142": "repair-4142-report.png"}
    for sample, value in samples.items():
        frame = sample.split("/")[-1]
        if frame not in images:
            continue
        repair = value["repair"]
        step = repair["steps"][0]
        chosen = next(item for item in step["candidates"]
                      if item["selected"] or (not step["adopted_retry"] and item["missing_only_choice"]))
        path = EVIDENCE / "batch-100" / images[frame]
        folder = Path(repair["directory"].split("/attempts/")[1]) / "scene_0_step_1/candidates"
        for state, (left, right) in (("first", (.035, .495)), ("candidate", (.515, .981))):
            crop(path, f"{frame}-{state}-scene.webp", (left, .067, right, .701))
            archive = "first" if state == "first" else chosen["id"]
            with np.load(OUTPUTS / "batch-100/attempts" / folder / archive / "evidence.npz") as layers:
                export_road_image(layers["previous"][4], layers["candidate"][4], f"{frame}-{state}-raster.webp")
        interval = longest_interval(OUTPUTS / "batch-100/attempts" / folder / "first/evidence.npz")
        expected = step["first"]["longest_missing_run_m"]
        assert interval and interval[1] - interval[0] == expected, (frame, interval, expected)
        cases[frame] = {"sample": sample, "first": step["first"], "final": step["final"],
                        "adopted": step["adopted_retry"], "candidate": chosen, "interval": interval,
                        "report": f"pritti-evidence/pritti-outpaint/batch-100/{images[frame]}"}
    return cases


def export_abc():
    cases = {}
    for source in sorted((OUTPUTS / "abc/comparison").glob("*/summary.json")):
        frame = source.parent.name.split("_")[-1]
        cases[frame] = json.loads(source.read_text(encoding="utf8"))
        for row, strategy in enumerate("ABC"):
            for step in (1, 2):
                sheet = source.with_name("abc_3d_comparison.png")
                x = .009 + (step - 1) * .499
                y = .065 + row * .324
                crop(sheet, f"{frame}-{strategy}-{step}.webp", (x, y, x + .483, y + .273))
                road = source.parent / f"{strategy}/visualizations/seed_0/scene_0_step_{step}/road.npz"
                export_abc_road(road, f"{frame}-{strategy}-{step}-road.webp")
    return cases


def export_abc_road(source, target):
    with np.load(source) as road:
        export_road_image(road["previous"], road["adopted"], target)


def export_road_image(previous, adopted, target):
    new = np.isfinite(adopted[120:128])
    old = np.isfinite(previous[:8])
    pixels = np.where(np.vstack([new, old])[:, :, None], [38, 98, 139], [228, 237, 244])
    pixels[7, old[0] & ~new[-1]] = [178, 42, 57]
    image = Image.fromarray(pixels.astype("uint8")).resize((1024, 128), Image.Resampling.NEAREST)
    ImageDraw.Draw(image).line([(0, 64), (1023, 64)], fill="#b22a39", width=2)
    image.save(ASSETS / target, lossless=True)


def export_method_previews():
    pdd = REPO / "methods/pdd/results/three-scales-v3.png"
    for index, scale in enumerate(("coarse", "medium", "fine")):
        left = index / 3
        crop(pdd, f"method-pdd-{scale}.webp", (left, .04, left + 1 / 3, .315))
    source = REPO / "methods/scene-scale-diffusion/results"
    crop(source / "carla-seed-44-3d-preview.png", "method-ssd.webp", (.48, .055, .997, .94))
    crop(source / "platform-seed-44-vs-7392.png", "method-ssd-7392.webp", (.51, .07, .99, .95))


def main():
    ASSETS.mkdir(exist_ok=True)
    centerline = export_meshes()
    export_method_previews()
    samples = json.loads((EVIDENCE / "batch-100/state.json").read_text(encoding="utf8"))["samples"]
    cases = export_candidates(samples)
    abc = export_abc()
    batch = []
    for sample, value in samples.items():
        screen = value["screen"]
        if screen["status"] != "done":
            raise ValueError(f"Unexpected unfinished screening: {sample}")
        first = screen["steps"][0]["final"]
        steps = value["repair"].get("steps", [])
        batch.append({"sample": sample, "screen": first, "steps": [
            {"first": item["first"], "final": item["final"], "adopted": item["adopted_retry"]}
            for item in steps]})
    data = {"meshCameras": MESH_CAMERAS, "centerline": centerline, "candidates": cases,
            "abc": abc, "batch": batch}
    (SITE / "cases.js").write_text("/* Exported by prepare-assets.py. */\nwindow.sceneCases = " +
                                   json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";\n",
                                   encoding="utf8")


if __name__ == "__main__":
    main()
