#!/usr/bin/env python3
"""Full, streaming SemCity dataset audit with machine-readable evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[2]
K_YAML = ROOT / "dataset" / "semantic-kitti.yaml"
C_YAML = ROOT / "dataset" / "carla.yaml"
EXPECTED_KITTI_VOXELS = 256 * 256 * 32
EXPECTED_CARLA_VOXELS = 128 * 128 * 8
POPCOUNT = np.asarray([int(i).bit_count() for i in range(256)], dtype=np.uint8)


def update_inventory(digest: "hashlib._Hash", path: Path, size: int) -> None:
    digest.update(f"{path.as_posix()}\0{size}\n".encode())


def audit_kitti(root: Path) -> dict:
    config = yaml.safe_load(K_YAML.read_text(encoding="utf-8"))
    splits = {"train": config["split"]["train"], "valid": config["split"]["valid"],
              "test": config["split"]["test"]}
    allowed = set(config["learning_map"])
    result = {
        "root": str(root), "expected_shape": [256, 256, 32], "sequences": {},
        "split_counts": {}, "official_code_validation_subsample_count": 0,
        "raw_label_histogram": {}, "mapped_label_histogram": {}, "invalid_voxels": 0,
        "errors": [],
    }
    raw_hist: Counter[int] = Counter()
    mapped_hist: Counter[int] = Counter()
    remap = np.zeros(max(allowed) + 1, dtype=np.int32)
    for source, target in config["learning_map"].items():
        remap[source] = target
    digest = hashlib.sha256()
    for split, sequence_ids in splits.items():
        split_count = 0
        for sequence_id in sequence_ids:
            sequence = f"{int(sequence_id):02d}"
            folder = root / sequence / "voxels"
            labels = {path.stem: path for path in folder.glob("*.label")}
            invalids = {path.stem: path for path in folder.glob("*.invalid")}
            missing_invalid = sorted(set(labels) - set(invalids))
            extra_invalid = sorted(set(invalids) - set(labels))
            sequence_errors = []
            if split != "test" and missing_invalid:
                sequence_errors.append({"missing_invalid": missing_invalid})
            if extra_invalid:
                sequence_errors.append({"extra_invalid": extra_invalid})
            for stem, label_path in sorted(labels.items()):
                label_size = label_path.stat().st_size
                update_inventory(digest, label_path.relative_to(root), label_size)
                if label_size != EXPECTED_KITTI_VOXELS * np.dtype(np.uint16).itemsize:
                    sequence_errors.append({"file": str(label_path), "label_bytes": label_size})
                    continue
                values = np.fromfile(label_path, dtype=np.uint16)
                counts = np.bincount(values, minlength=len(remap))
                present = np.flatnonzero(counts)
                unknown = sorted(int(value) for value in present if int(value) not in allowed)
                if unknown:
                    sequence_errors.append({"file": str(label_path), "unknown_raw_labels": unknown})
                for value in present:
                    count = int(counts[value])
                    raw_hist[int(value)] += count
                    if int(value) < len(remap):
                        mapped_hist[int(remap[int(value)])] += count
                invalid_path = invalids.get(stem)
                if invalid_path is not None:
                    invalid_size = invalid_path.stat().st_size
                    update_inventory(digest, invalid_path.relative_to(root), invalid_size)
                    if invalid_size != EXPECTED_KITTI_VOXELS // 8:
                        sequence_errors.append({"file": str(invalid_path), "invalid_bytes": invalid_size})
                    else:
                        packed = np.fromfile(invalid_path, dtype=np.uint8)
                        result["invalid_voxels"] += int(POPCOUNT[packed].sum(dtype=np.uint64))
            split_count += len(labels)
            result["sequences"][sequence] = {
                "split": split, "labels": len(labels), "invalids": len(invalids),
                "errors": sequence_errors,
            }
            result["errors"].extend({"sequence": sequence, **error} for error in sequence_errors)
            if split == "valid":
                result["official_code_validation_subsample_count"] += sum(int(stem) % 5 == 0 for stem in labels)
        result["split_counts"][split] = split_count
    result["raw_label_histogram"] = {str(key): raw_hist[key] for key in sorted(raw_hist)}
    result["mapped_label_histogram"] = {str(key): mapped_hist[key] for key in sorted(mapped_hist)}
    result["inventory_sha256"] = digest.hexdigest()
    result["complete"] = not result["errors"] and result["split_counts"]["train"] > 0 and result["split_counts"]["valid"] > 0
    return result


def audit_carla(root: Path) -> dict:
    config = yaml.safe_load(C_YAML.read_text(encoding="utf-8"))
    splits = {"train": config["split"]["train"], "valid": config["split"]["valid"]}
    allowed = set(config["learning_map"])
    result = {
        "root": str(root), "expected_shape": [128, 128, 8], "sequences": {},
        "split_counts": {}, "raw_label_histogram": {}, "mapped_label_histogram": {},
        "valid_voxels": 0, "errors": [],
    }
    raw_hist: Counter[int] = Counter()
    mapped_hist: Counter[int] = Counter()
    digest = hashlib.sha256()
    for split, sequence_ids in splits.items():
        split_count = 0
        for sequence in sequence_ids:
            folder = root / sequence / "voxels"
            labels = {path.stem: path for path in folder.glob("*.label")}
            valids = {path.stem: path for path in folder.glob("*.bin")}
            errors = []
            if not (folder / "params.json").is_file():
                errors.append({"missing": str(folder / "params.json")})
            missing_valid = sorted(set(labels) - set(valids))
            extra_valid = sorted(set(valids) - set(labels))
            if missing_valid:
                errors.append({"missing_bin": missing_valid})
            if extra_valid:
                errors.append({"extra_bin": extra_valid})
            for stem, label_path in sorted(labels.items()):
                size = label_path.stat().st_size
                update_inventory(digest, label_path.relative_to(root), size)
                if size != EXPECTED_CARLA_VOXELS * np.dtype(np.uint32).itemsize:
                    errors.append({"file": str(label_path), "label_bytes": size})
                    continue
                values = np.fromfile(label_path, dtype=np.uint32)
                counts = np.bincount(values)
                present = np.flatnonzero(counts)
                unknown = sorted(int(value) for value in present if int(value) not in allowed)
                if unknown:
                    errors.append({"file": str(label_path), "unknown_raw_labels": unknown})
                for value in present:
                    count = int(counts[value])
                    raw_hist[int(value)] += count
                    if int(value) in config["learning_map"]:
                        mapped_hist[int(config["learning_map"][int(value)])] += count
                valid_path = valids.get(stem)
                if valid_path is not None:
                    valid_size = valid_path.stat().st_size
                    update_inventory(digest, valid_path.relative_to(root), valid_size)
                    if valid_size != EXPECTED_CARLA_VOXELS * np.dtype(np.float32).itemsize:
                        errors.append({"file": str(valid_path), "bin_bytes": valid_size})
                    else:
                        valid = np.fromfile(valid_path, dtype=np.float32)
                        if not np.isfinite(valid).all():
                            errors.append({"file": str(valid_path), "non_finite_bin": True})
                        result["valid_voxels"] += int(np.count_nonzero(valid))
            split_count += len(labels)
            result["sequences"][sequence] = {"split": split, "labels": len(labels),
                                              "bins": len(valids), "errors": errors}
            result["errors"].extend({"sequence": sequence, **error} for error in errors)
        result["split_counts"][split] = split_count
    result["raw_label_histogram"] = {str(key): raw_hist[key] for key in sorted(raw_hist)}
    result["mapped_label_histogram"] = {str(key): mapped_hist[key] for key in sorted(mapped_hist)}
    result["inventory_sha256"] = digest.hexdigest()
    result["complete"] = not result["errors"] and all(result["split_counts"].values())
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kitti-root", type=Path,
                        default=Path("/mnt/sdb/yqf/semcity/data/dataset/sequences"))
    parser.add_argument("--carla-root", type=Path,
                        default=Path("/mnt/sdb/yqf/semcity/data/carla/sequences"))
    parser.add_argument("--dataset", choices=["kitti", "carla", "both"], default="both")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "repro" / "evidence" / "stage1_dataset_audit.json")
    args = parser.parse_args()
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat()}
    if args.dataset in {"kitti", "both"}:
        report["semantickitti"] = audit_kitti(args.kitti_root)
    if args.dataset in {"carla", "both"}:
        report["carlasc"] = audit_carla(args.carla_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = {key: {"complete": value["complete"], "split_counts": value["split_counts"],
                     "error_count": len(value["errors"])}
               for key, value in report.items() if isinstance(value, dict) and "complete" in value}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(args.output)


if __name__ == "__main__":
    main()
