"""Export the fixed Town10 completion runs as lossless top-down maps and site data."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from compare_completion import compare_run, scores
from export_sample import GRID_SHAPE, LABELS


FRAMES = (
    "town10-heavy-000000",
    "town10-heavy-000600",
    "town10-medium-000900",
    "town10-light-000300",
    "town10-light-001200",
)
VIEWS = ("input", "prediction", "truth", "recovered", "falsePositive", "missed")
BACKGROUND = (247, 250, 251)
IGNORED = (220, 229, 235)
LIDAR = (23, 93, 122)
ERROR_COLORS = ((20, 120, 100), (186, 72, 49), (34, 89, 181))
PALETTE = np.asarray(
    [BACKGROUND] + [tuple(bytes.fromhex(color[1:])) for _, color in LABELS[1:]],
    dtype=np.uint8,
)


def read_arrays(folder):
    return tuple(
        np.load(folder / f"{name}.npy", allow_pickle=False)
        for name in ("observation", "prediction", "ground_truth", "valid_mask")
    )


def maps(observation, prediction, truth, valid):
    if not np.isin(prediction[valid], range(len(LABELS))).all() or not np.isin(
        truth[valid], range(len(LABELS))
    ).all():
        raise ValueError("Unexpected semantic label in the valid region")
    background = np.where(valid.any(axis=2)[..., None], BACKGROUND, IGNORED).astype(np.uint8)
    hits = observation.astype(bool)
    lidar = background.copy()
    lidar[(hits & valid).any(axis=2)] = LIDAR

    def semantic(volume):
        occupied = (volume != 0) & valid
        height = np.argmax(occupied[..., ::-1], axis=2)
        labels = np.take_along_axis(volume[..., ::-1], height[..., None], axis=2)[..., 0]
        visible = occupied.any(axis=2)
        image = background.copy()
        image[visible] = PALETTE[labels[visible]]
        return image

    found = prediction != 0
    expected = truth != 0
    context = background.copy()
    context[(expected & valid).any(axis=2)] = (190, 204, 212)
    errors = []
    for mask, color in zip(
        (~hits & found & expected, found & ~expected, ~found & expected),
        ERROR_COLORS, strict=True,
    ):
        image = context.copy()
        image[(mask & valid).any(axis=2)] = color
        errors.append(image)
    # Native +Y points right. Its minimum goes at the top so display +Y points up.
    return [image.transpose(1, 0, 2) for image in (lidar, semantic(prediction), semantic(truth), *errors)]


def pooled(rows):
    def occupancy(key):
        return scores({name: sum(row["comparison"][key][name] for row in rows)
                       for name in ("tp", "fp", "fn")})

    classes = []
    for label_id, (name, _) in enumerate(LABELS[1:], 1):
        entries = [row["classes"][label_id] for row in rows]
        intersection = sum(entry["intersection"] for entry in entries)
        union = sum(entry["union"] for entry in entries)
        classes.append({
            "id": label_id, "name": name, "intersection": intersection, "union": union,
            "iou": intersection / union if union else None,
        })
    return {"baseline": occupancy("lidar_only"), "prediction": occupancy("completion"), "classes": classes}


def export(runs, site, levels, pattern="random"):
    by_level = {level: [] for level in levels}
    frames = []
    sheets = {}
    width, height, _ = GRID_SHAPE
    assets = site / "assets" / "ssd-completion"
    for frame_key in FRAMES:
        original = runs / f"completion-{frame_key}"
        original_observation, _, original_truth, original_valid = read_arrays(original)
        previous = original_observation
        sheet = Image.new("RGB", (width * len(VIEWS), height * len(levels)))
        readings = {}
        for index, level in enumerate(levels):
            variants = "completion-density" if pattern == "random" else "structure-consistency/sector"
            folder = original if level == 100 else runs / variants / frame_key / str(level)
            observation, prediction, truth, valid = read_arrays(folder)
            record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
            comparison = compare_run(folder)
            if (not np.array_equal(valid, original_valid)
                    or not np.array_equal(truth, original_truth)
                    or (observation > previous).any()
                    or record.get("observation_percent", 100) != level
                    or record["seed"] != 42 or record["diffusion_steps"] != 100
                    or record["checkpoint"] != "conditional_discrete_diffusion.tar"
                    or (level < 100 and record.get("thinning_seed") != 0)
                    or (level < 100 and record.get("observation_pattern", "random") != pattern)
                    or int(observation.sum()) != max(1, int(original_observation.sum()) * level // 100)):
                raise ValueError(f"Run does not match the fixed-density protocol: {folder}")
            previous = observation
            classes = {row["id"]: row for row in record["per_class_iou"]}
            by_level[level].append({"comparison": comparison, "classes": classes})
            readings[level] = {
                "hits": int(observation.sum()),
                "baseline": comparison["lidar_only"],
                "prediction": comparison["completion"],
                "recovered": comparison["completion_without_lidar_hit"]["tp"],
                "semantic": record["semantic_miou"],
                "road": classes[6]["iou"],
                "vehicle": classes[10]["iou"],
            }
            for column, image in enumerate(maps(observation, prediction, truth, valid)):
                sheet.paste(Image.fromarray(image), (column * width, index * height))
        sheets[frame_key] = sheet
        frames.append({"id": frame_key, "readings": readings})
    data = {
        "levels": levels, "views": VIEWS, "tile": [width, height], "frames": frames,
        "pooled": {level: pooled(rows) for level, rows in by_level.items()},
    }
    code = "// Generated by methods/scene-scale-diffusion/export_completion_viewer.py.\n"
    suffix = "-sector" if pattern == "sector" else ""
    global_name = "ssdCompletionSectorData" if pattern == "sector" else "ssdCompletionData"
    code += f"window.{global_name} = " + json.dumps(data, separators=(",", ":")) + ";\n"
    assets.mkdir(parents=True, exist_ok=True)
    for frame_key, sheet in sheets.items():
        sheet.save(assets / f"{frame_key}{suffix}.png", optimize=True)
    (site / f"completion{suffix}-data.js").write_text(code, encoding="utf-8")
    for level, results in data["pooled"].items():
        print(f"{level}%: baseline {results['baseline']['iou']:.2%}, "
              f"completion {results['prediction']['iou']:.2%}, FP {results['prediction']['fp']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("outputs/scene-scale-diffusion"))
    parser.add_argument("--site", type=Path, default=Path("docs/project-site"))
    parser.add_argument("--baseline-only", action="store_true", help="Export the existing 100% observations")
    parser.add_argument("--pattern", choices=("random", "sector"), default="random")
    args = parser.parse_args()
    export(args.runs, args.site, (100,) if args.baseline_only else (100, 50, 25), args.pattern)


if __name__ == "__main__":
    main()
