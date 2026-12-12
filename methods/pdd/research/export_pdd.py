"""Export successfully generated PDD stages to the course platform contract."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import yaml

from run_pdd import UPSTREAM
STAGES = {
    "s1": ("coarse", (32, 32, 4), "Generated/result_0.txt"),
    "s2": ("medium", (64, 64, 8), "Generated/result_0_0.txt"),
    "s3": ("fine", (256, 256, 16), "GeneratedFusion/merged_0.txt"),
}
SCENE_SIZE = np.array([51.2, 51.2, 3.0])
ORIGIN = np.array([-25.6, -25.6, -2.0])
V3 = "source-supported-small-gaps-v3"
ALIGNED_FINE = {"five-padded-border-tiles-v1", "in-domain-nine-tiles-center-v2", V3}


def read_native(path, shape, labels):
    rows = np.loadtxt(path, ndmin=2)
    if (rows.shape[1] != 4 or not rows.size or not np.isfinite(rows).all()
            or not np.equal(rows, np.floor(rows)).all()):
        raise ValueError(f"Expected nonempty integer [label,x,y,z] rows in {path}")
    data = rows.astype(np.int64)
    indexes = data[:, 1:]
    if np.any(indexes < 0) or np.any(indexes >= shape) or set(data[:, 0]) - labels:
        raise ValueError(f"Voxel coordinates or labels outside the declared range in {path}")
    if len(np.unique(indexes, axis=0)) != len(indexes):
        raise ValueError(f"Duplicate coordinates in {path}")
    return data


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample_id")
    parser.add_argument("output", type=Path)
    parser.add_argument("--s1", type=Path, required=True, help="S1 run directory")
    parser.add_argument("--s2", type=Path, help="S2 run directory")
    parser.add_argument("--s3", type=Path, help="S3 run directory")
    args = parser.parse_args()
    if args.s3 is not None and args.s2 is None:
        parser.error("Fine export requires the actual medium-stage condition.")
    palette = yaml.safe_load((UPSTREAM / "datasets/carla.yaml").read_text(encoding="utf-8"))
    labels = [
        {"id": label, "name": name, "role": "empty" if label == 0 else "semantic",
         "color": "#" + "".join(f"{value:02X}" for value in palette["remap_color_map"][label])}
        for label, name in palette["label_to_names"].items()
    ]
    occupied = {label["id"] for label in labels if label["role"] == "semantic"}
    prepared = []
    previous_path = None
    for stage, (role, shape, relative_path) in STAGES.items():
        run = getattr(args, stage)
        if run is None:
            continue
        metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        source = run / "generated/sample" / relative_path
        if stage == "s3" and metrics.get("variant") == V3:
            source = run / "result.txt"
            if (hashlib.sha256(source.read_bytes()).hexdigest() != metrics["output_sha256"]
                    or metrics["coverage_xy"] != shape[0] * shape[1]):
                raise ValueError(f"V3 result does not match its full-coverage record in {run}")
            run = Path(metrics["source_run"])
            native_metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
            metrics = dict(native_metrics, **metrics)
        if metrics["stage"] != stage or metrics["exit_code"] or metrics["missing_outputs"]:
            raise ValueError(f"Expected a successful {stage} run in {run}")
        if previous_path is not None:
            config = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
            used = list(Path(config["prev_scene_path"]).rglob("*.txt"))
            if len(used) != 1 or used[0].read_bytes() != previous_path.read_bytes():
                raise ValueError(f"{run} does not cite the given preceding result.")
        prepared.append((role, shape, source, read_native(source, shape, occupied), run, metrics))
        previous_path = source

    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    (output / "source").mkdir()
    (output / "display").mkdir()
    states = []
    weights = {}
    code_fingerprint = hashlib.sha256()
    code_files = sorted(
        path for path in UPSTREAM.rglob("*")
        if path.is_file() and path.suffix in {".py", ".yaml"}
        and path.relative_to(UPSTREAM).parts[0] not in {"data", "generated", "infinite_generation", "checkpoints"}
    )
    for path in code_files:
        code_fingerprint.update(path.relative_to(UPSTREAM).as_posix().encode("utf-8") + b"\0")
        code_fingerprint.update(path.read_bytes() + b"\0")
    for role, shape, source, native, run, metrics in prepared:
        native_path = f"source/{role}.txt"
        display_path = f"display/{role}.json"
        shutil.copyfile(source, output / native_path)
        config = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
        weights[role] = {"file": Path(config["resume_path"]).name, "sha256": metrics["checkpoint_sha256"]}
        evidence = (run / "run.log").read_text(encoding="utf-8").replace(str(UPSTREAM), "PDD upstream")
        # Machine-local paths are replaced by the original file names for the sample bundle.
        for key in ("resume_path", "infer_data_path", "quantized_infer_data_path", "prev_scene_path"):
            if config.get(key):
                local_path = config[key]
                config[key] = Path(local_path).name
                evidence = evidence.replace(local_path, config[key])
        (output / f"source/{role}.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        (output / f"source/{role}.log").write_text(evidence, encoding="utf-8")
        write_json(output / f"source/{role}-metrics.json", metrics)
        size = SCENE_SIZE / shape
        # Official fine fusion uses Y origins eight cells below the source tile crops.
        repaired = metrics.get("variant") in ALIGNED_FINE
        index_offset = np.array([0, 8, 0]) if role == "fine" and not repaired else np.zeros(3, dtype=int)
        centers = np.round(ORIGIN + (native[:, 1:] + index_offset + 0.5) * size, 8)
        points = [[*center, int(label)] for label, center in zip(native[:, 0], centers.tolist())]
        write_json(output / display_path, {"voxel_size_xyz": size.tolist(), "points": points})
        states.append({"id": role, "role": role, "format": "voxel_points_json", "path": display_path,
                       "native_path": native_path, "native_order": ["label", "x", "y", "z"],
                       "native_shape_xyz": list(shape), "config_path": f"source/{role}.yaml",
                       "log_path": f"source/{role}.log",
                       "coverage_variant": metrics.get("variant", "official-default"),
                       "native_to_scene_index_offset_xyz": index_offset.tolist()})
    write_json(output / "manifest.json", {
        "schema_version": "1.0", "method": "pdd", "sample_id": args.sample_id, "task": "generation",
        "provenance": {"dataset": "CarlaSC Cartesian Finer", "code_version": f"local-source-sha256:{code_fingerprint.hexdigest()}",
                       "weights": weights, "config_path": "source/coarse.yaml", "log_path": "source/coarse.log"},
        "coordinates": {"unit": "m", "handedness": "right", "up": "+Z",
                        "grid_min_xyz": ORIGIN.tolist(), "extent_xyz": SCENE_SIZE.tolist(),
                        "conversion": "Scene-local XYZ follows the official visualizer index order. "
                                      "Center = grid_min + (index + state index offset + 0.5) * voxel_size. "
                                      "Nominal CarlaSC extent. No cross-method pose registration."},
        "labels": labels, "states": states,
        "regions": [
            {"id": "fine-uncovered-x", "state_id": "fine", "role": "issue",
             "min_xyz": [24.0, -25.6, -2.0], "max_xyz": [25.6, 25.6, 1.0],
             "description": "Default fine tile coverage leaves this boundary strip ungenerated."},
            {"id": "fine-uncovered-y", "state_id": "fine", "role": "issue",
             "min_xyz": [-25.6, -25.6, -2.0], "max_xyz": [24.0, -24.0, 1.0],
             "description": "Default fine tile coverage leaves this boundary strip ungenerated."},
        ] if args.s3 is not None and not any(m.get("variant") in ALIGNED_FINE for _,_,_,_,_,m in prepared) else [],
    })
    print(output / "manifest.json")


if __name__ == "__main__":
    main()
