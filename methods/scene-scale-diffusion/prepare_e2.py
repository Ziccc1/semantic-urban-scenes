"""Prepare and verify one native SSD/PDD CarlaSC comparison window."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw


JUNCTION_XY = (43, 72, 1, 39)


def geometry(path):
    params = json.loads(path.read_text(encoding="utf-8"))
    if params["coordinates"] != "cartesian":
        raise ValueError(f"Expected Cartesian grid: {path}")
    return (tuple(map(int, params["grid_size"])),
            np.array(params["min_bound"]), np.array(params["max_bound"]))


def blocks(volume, shape):
    factors = tuple(source // target for source, target in zip(volume.shape, shape, strict=True))
    if tuple(target * factor for target, factor in zip(shape, factors, strict=True)) != volume.shape:
        raise ValueError("The fine grid must divide exactly into target cells")
    return volume.reshape(tuple(value for group in zip(shape, factors, strict=True) for value in group))


def pdd_quantize(labels, shape, classes):
    """PDD's default preprocessing: most frequent nonzero remapped label per block."""
    tiles = blocks(labels, shape)
    histograms = np.stack([(tiles == label).sum(axis=(1, 3, 5)) for label in classes])
    return np.where(histograms.max(axis=0) > 0, np.argmax(histograms, axis=0) + 1, 0).astype(np.uint8)


def file_info(path):
    return {"name": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def class_iou(a, b, mask, labels):
    result = {}
    for name, test in labels.items():
        a_hits, b_hits = test(a), test(b)
        shared = int((a_hits & b_hits & mask).sum())
        union = int(((a_hits | b_hits) & mask).sum())
        result[name] = {"intersection": shared, "union": union, "iou": shared / union if union else None}
    return result


def road_panels(pdd_input, fine, ssd_target, ssd_prediction, shared):
    return (
        ("PDD coarse condition", np.repeat(np.repeat((pdd_input == 6).any(axis=2), 4, axis=0), 4, axis=1)),
        ("PDD fine reference", ((fine == 6) & shared).any(axis=2)),
        ("SSD native reference", ((ssd_target == 6) & shared).any(axis=2)),
        ("SSD original prediction", ((ssd_prediction == 6) & shared).any(axis=2)),
    )


def save_preview(path, panels, shared):
    canvas = Image.new("RGB", (1096, 328), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 10), "Town07 Heavy / 000000   |   Identical XY extents, metre-scale aligned grids",
              fill="black")
    support = shared.any(axis=2)
    for index, (label, road) in enumerate(panels):
        pixels = np.full((*road.shape, 3), (237, 242, 246), dtype=np.uint8)
        pixels[road] = (32, 113, 69)
        pixels[~support] = (178, 184, 193)
        x = 12 + 272 * index
        draw.text((x, 36), label, fill="black")
        panel = Image.fromarray(pixels.swapaxes(0, 1)).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        canvas.paste(panel.resize((256, 256), Image.Resampling.NEAREST), (x, 53))
        x0, x1, y0, y1 = JUNCTION_XY
        draw.rectangle((x + 2 * x0, 53 + 2 * (128 - y1), x + 2 * x1, 53 + 2 * (128 - y0)),
                       outline=(237, 146, 44), width=2)
    draw.text((12, 313), "Green: road    Gray: no shared valid column    Fine reference projected to the SSD grid",
              fill="black")
    canvas.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame", type=Path, required=True)
    parser.add_argument("--fine", type=Path, required=True)
    parser.add_argument("--ssd", type=Path, required=True)
    parser.add_argument("--pdd-config", type=Path, required=True)
    parser.add_argument("--ssd-config", type=Path, required=True)
    parser.add_argument("--arrays", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    metadata = json.loads((args.frame / "frame.json").read_text(encoding="utf-8"))
    frame_id = metadata["frame"]
    if frame_id != "000000" or "/Town07_Heavy/" not in metadata["scene"]:
        raise ValueError("This audit is defined for Town07 Heavy / 000000")
    original_shape, lower, upper = geometry(args.frame / "params.json")
    fine_shape, fine_lower, fine_upper = geometry(args.fine / "params.json")
    if (tuple(axis * 2 for axis in original_shape) != fine_shape
            or not np.array_equal(lower, fine_lower) or not np.array_equal(upper, fine_upper)):
        raise ValueError("The native SSD and PDD references do not describe the same spatial extent")

    pdd_map, ssd_map = (
        yaml.safe_load(path.read_text(encoding="utf-8"))["learning_map"]
        for path in (args.pdd_config, args.ssd_config)
    )
    if pdd_map != ssd_map:
        raise ValueError("The PDD and SSD learning maps differ")
    lut = np.array([pdd_map[key] for key in range(len(pdd_map))], dtype=np.uint8)
    fine_labels = args.fine / f"{frame_id}.label"
    fine_eval = args.fine / f"{frame_id}.bin"
    raw_fine = np.fromfile(fine_labels, "u1").reshape(fine_shape)
    fine_mask = np.fromfile(fine_eval, "u1").reshape(fine_shape)
    if not np.isin(fine_mask, (0, 1)).all():
        raise ValueError("Unexpected bytes in the finer evaluation mask")
    remapped = lut[raw_fine]
    pdd_shapes = ((32, 32, 4), (64, 64, 8))
    pdd_input, medium_reference = (pdd_quantize(remapped, shape, range(1, 11)) for shape in pdd_shapes)

    original_raw = np.fromfile(args.frame / "ground_truth.label", "<u4").reshape(original_shape)
    original_valid = np.fromfile(args.frame / "eval_counts.bin", "<f4").reshape(original_shape) > 0
    valid, target, predicted = (
        np.load(args.ssd / (name + ".npy"), allow_pickle=False)
        for name in ("valid_mask", "ground_truth", "prediction")
    )
    ssd_metadata = json.loads((args.ssd / "run.json").read_text(encoding="utf-8"))
    if (ssd_metadata["frame"] != metadata or not np.array_equal(original_valid, valid)
            or not np.array_equal(lut[original_raw[valid]], target[valid])):
        raise ValueError("The saved SSD prediction belongs to a different reference")
    fine_supported = blocks(fine_mask > 0, original_shape).any(axis=(1, 3, 5))
    shared = valid & fine_supported
    coarse_reference = pdd_quantize(np.where(fine_mask, remapped, 0), original_shape, range(1, 11))
    labels = {"occupancy": lambda volume: volume != 0, "building": lambda volume: volume == 1,
              "road": lambda volume: volume == 6, "sidewalk": lambda volume: volume == 8,
              "vehicle": lambda volume: volume == 10}
    panels = road_panels(pdd_input, coarse_reference, target, predicted, shared)
    x0, x1, y0, y1 = JUNCTION_XY
    junction = tuple(slice(start, end) for start, end in ((x0, x1), (y0, y1)))
    shared_columns = shared.any(axis=2)[junction]
    branch_columns = {
        label: int((road[junction] & shared_columns).sum()) for label, road in panels
    }
    arrays = {
        "pdd-coarse-input": pdd_input,
        "pdd-medium-reference": medium_reference,
        "pdd-fine-reference": remapped,
        "pdd-fine-valid": fine_mask.astype(bool),
        "fine-reference-on-ssd-grid": coarse_reference,
        "shared-valid-on-ssd-grid": shared,
        "ssd-prediction": predicted,
    }
    args.arrays.mkdir(parents=True, exist_ok=True)
    for name, array in arrays.items():
        np.save(args.arrays / f"{name}.npy", array)
    report = {
        "frame": metadata,
        "pdd_input_policy": "Public PDD preprocessing: remap labels, then majority of nonzero labels.",
        "origin_xyz_m": lower.tolist(),
        "maximum_xyz_m": upper.tolist(),
        "ssd_voxel_size_xyz_m": ((upper - lower) / original_shape).tolist(),
        "pdd_voxel_size_xyz_m": ((upper - lower) / fine_shape).tolist(),
        "pdd_fine_reference_source": "https://curly-dataset-public.s3.us-east-2.amazonaws.com/CARLA/eval_fine.zip",
        "native_reference_files": [file_info(path) for path in (fine_labels, fine_eval)],
        "arrays": {name: list(array.shape) for name, array in arrays.items()},
        "shared_valid_voxels_on_ssd_grid": int(shared.sum()),
        "ssd_valid_voxels": int(valid.sum()),
        "fine_supported_voxels_on_ssd_grid": int(fine_supported.sum()),
        "native_ground_truth_agreement": class_iou(target, coarse_reference, shared, labels),
        "ssd_prediction_vs_ssd_reference": class_iou(predicted, target, shared, labels),
        "illustrative_branch": {
            "xy_index_bounds_exclusive_upper": list(JUNCTION_XY),
            "selection": "Chosen after visual review; illustrative case only.",
            "road_columns": branch_columns,
        },
        "pdd_prediction_status": "Original team prediction unavailable; aligned inputs prepared.",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    save_preview(args.report.with_name("e2-reference-preview.png"), panels, shared)


if __name__ == "__main__":
    main()
