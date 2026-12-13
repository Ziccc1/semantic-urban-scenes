"""Build the Town07 Heavy 000000 E2 same-location diagnostic from archived arrays."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from prepare_e2 import JUNCTION_XY, blocks


SAMPLE = "Town07_Heavy-000000"
ROAD = 6


def read_state(manifest, folder, name, bounds, *, sample_id=SAMPLE):
    state = manifest["states"][f"{sample_id}/{name}"]
    compressed = (folder / state["url"]).read_bytes()
    decoded = gzip.decompress(compressed)
    for data, key in ((compressed, "sha256"), (decoded, "decoded_sha256")):
        if hashlib.sha256(data).hexdigest() != state[key]:
            raise ValueError(f"PDD state hash mismatch: {name}")
    shape = tuple(state["shape"])
    lower, upper = bounds
    if (state["storage_order"] != "C" or not np.allclose(state["origin_xyz"], lower)
            or not np.allclose(np.array(state["origin_xyz"]) + shape * np.array(state["voxel_size_xyz"]), upper)):
        raise ValueError(f"PDD state does not share the SSD bounds: {name}")
    array = np.frombuffer(decoded, dtype=np.uint8).reshape(shape)
    if array.max() > 10 or np.count_nonzero(array) != state["occupied_xyz"]:
        raise ValueError(f"Unexpected values in PDD state: {name}")
    return array, {key: state[key] for key in ("id", "source", "url", "shape", "decoded_sha256")}


def road_columns(volume, fine_valid, xy_shape):
    native_valid = blocks(fine_valid, volume.shape).any(axis=(1, 3, 5))
    road = ((volume == ROAD) & native_valid).any(axis=2)
    if road.shape[0] > xy_shape[0]:
        factor = road.shape[0] // xy_shape[0]
        return road.reshape(xy_shape[0], factor, xy_shape[1], factor).any(axis=(1, 3))
    factor = xy_shape[0] // road.shape[0]
    return road.repeat(factor, axis=0).repeat(factor, axis=1)


def save_figure(path, panels, valid, *, title="Town07 Heavy / 000000", roi=JUNCTION_XY):
    canvas = Image.new("RGB", (1140, 630), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((14, 10), f"E2 | CarlaSC {title} | Same 51.2 x 51.2 m field of view", fill="black", font_size=20)
    for i, (name, mask) in enumerate(panels.items()):
        pixels = np.full((*mask.shape, 3), (237, 242, 246), dtype=np.uint8)
        pixels[mask] = (38, 91, 141) if i == 0 else (32, 113, 69)
        pixels[~valid] = (178, 184, 193)
        x, y = 14 + i % 4 * 282, 68 + i // 4 * 280
        draw.text((x, y - 22), name, fill="black", font_size=16)
        panel = Image.fromarray(pixels.swapaxes(0, 1)).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        canvas.paste(panel.resize((256, 256), Image.Resampling.NEAREST), (x, y))
        if roi is not None:
            x0, x1, y0, y1 = roi
            draw.rectangle((x + 2 * x0, y + 2 * (128 - y1), x + 2 * x1 - 1, y + 2 * (128 - y0) - 1),
                           outline=(208, 105, 28), width=2)
    legend = "Blue: unlabeled LiDAR hit   Green: road   Gray: outside shared support"
    if roi is not None:
        legend += "   Orange: fixed diagnostic region"
    draw.text((14, 611), legend, fill="black", font_size=13)
    canvas.save(path)


def compare(args):
    manifest = json.loads(args.pdd_manifest.read_text(encoding="utf-8"))
    audit = json.loads(args.reference_audit.read_text(encoding="utf-8"))
    ssd_run = json.loads((args.ssd / "run.json").read_text(encoding="utf-8"))
    if ssd_run["frame"] != audit["frame"] or ssd_run["observation_percent"] != 100:
        raise ValueError("Expected the original SSD observation for the audited frame")
    road_label = next(label for label in manifest["labels"] if label["name"] == "Road")
    if manifest["coordinates"]["axes"] != "XYZ" or road_label["id"] != ROAD:
        raise ValueError("Unexpected PDD axis or road label")
    bounds = tuple(np.array(audit[key]) for key in ("origin_xyz_m", "maximum_xyz_m"))
    states, provenance = {}, {}
    for name in ("S1", "S2", "S3", "GT"):
        states[name], provenance[name] = read_state(manifest, args.pdd_manifest.parent, name, bounds)
    prepared = {name: np.load(args.prepared / (name + ".npy"), allow_pickle=False)
                for name in ("pdd-coarse-input", "pdd-fine-reference", "pdd-fine-valid", "shared-valid-on-ssd-grid",
                             "ssd-prediction")}
    ssd = {name: np.load(args.ssd / (name + ".npy"), allow_pickle=False)
           for name in ("observation", "prediction", "ground_truth", "valid_mask")}
    fine_valid = prepared["pdd-fine-valid"]
    shared = ssd["valid_mask"] & blocks(fine_valid, ssd["valid_mask"].shape).any(axis=(1, 3, 5))
    for actual, expected in ((states["S1"], prepared["pdd-coarse-input"]),
                             (states["GT"], prepared["pdd-fine-reference"]),
                             (ssd["prediction"], prepared["ssd-prediction"]),
                             (shared, prepared["shared-valid-on-ssd-grid"])):
        if not np.array_equal(actual, expected):
            raise ValueError("Archived arrays disagree with the previous native alignment audit")
    valid_xy = shared.any(axis=2)
    panels = {
        "SSD LiDAR hits": (ssd["observation"].astype(bool) & shared).any(axis=2),
        "SSD prediction": ((ssd["prediction"] == ROAD) & shared).any(axis=2),
        "SSD reference": ((ssd["ground_truth"] == ROAD) & shared).any(axis=2),
        "PDD fine reference": road_columns(states["GT"], fine_valid, valid_xy.shape),
        "PDD S1 coarse input": road_columns(states["S1"], fine_valid, valid_xy.shape),
        "PDD S2 medium prediction": road_columns(states["S2"], fine_valid, valid_xy.shape),
        "PDD S3 fine prediction (V3)": road_columns(states["S3"], fine_valid, valid_xy.shape),
    }
    x0, x1, y0, y1 = JUNCTION_XY
    region = np.s_[x0:x1, y0:y1]
    reference_region = (panels["PDD fine reference"] & valid_xy)[region]
    result = {
        "scope": "One previously selected diagnostic region. Aggregate public scoring deferred.",
        "sample_id": SAMPLE, "frame": audit["frame"], "pdd_states": provenance,
        "projected_shared_valid_ssd_voxels": int(shared.sum()),
        "pdd_s1_matches_reconstructed_input": True, "pdd_gt_matches_native_reference": True,
        "roi_xy_bounds_upper_exclusive": list(JUNCTION_XY),
        "roi_projection": "Apply each native valid mask, project any road onto XY at SSD pitch, then restrict to shared XY support. SSD LiDAR is unlabeled.",
        "roi_column_counts": {name: int((mask & valid_xy)[region].sum()) for name, mask in panels.items()},
        "roi_road_columns_overlapping_pdd_fine_reference": {
            name: int((mask[region] & reference_region).sum()) for name, mask in panels.items()
            if name.startswith("PDD S") or name == "SSD prediction"
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    save_figure(args.report.with_suffix(".png"), panels, valid_xy)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pdd-manifest", "reference-audit", "prepared", "ssd", "report"):
        parser.add_argument("--" + name, required=True, type=Path)
    compare(parser.parse_args())
