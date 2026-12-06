#!/usr/bin/env python3
"""Fast split-aware preflight; use audit_datasets.py for the streaming full audit."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import torch
import yaml

from common import ROOT, UPSTREAM_COMMIT


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--allow-no-cuda", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / "dataset/semantic-kitti.yaml").read_text())
    required = sorted({int(x) for name in ("train", "valid") for x in config["split"][name]})
    errors = []
    counts = {}
    for sequence_id in required:
        folder = args.data_root / f"{sequence_id:02d}" / "voxels"
        labels = {p.stem for p in folder.glob("*.label")}
        invalid = {p.stem for p in folder.glob("*.invalid")}
        counts[f"{sequence_id:02d}"] = len(labels)
        if not labels or labels != invalid:
            errors.append(f"sequence {sequence_id:02d}: label/invalid pairs are missing or unequal")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    if head.stdout.strip() != UPSTREAM_COMMIT:
        errors.append(f"upstream commit mismatch: {head.stdout.strip()}")
    if torch.__version__.split("+")[0] != "2.1.0" or torch.version.cuda != "11.8":
        errors.append(f"expected torch 2.1.0 CUDA 11.8 build, got {torch.__version__} CUDA {torch.version.cuda}")
    if not torch.cuda.is_available() and not args.allow_no_cuda:
        errors.append("CUDA unavailable")
    payload = {"upstream_commit": head.stdout.strip(), "required_sequences": required,
               "counts": counts, "total": sum(counts.values()), "cuda_available": torch.cuda.is_available(),
               "torch": torch.__version__, "torch_cuda": torch.version.cuda, "errors": errors}
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
