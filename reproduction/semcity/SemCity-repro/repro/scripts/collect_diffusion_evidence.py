#!/usr/bin/env python3
"""Validate and freeze provenance for the completed 50k diffusion run."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

from common import sha256, write_json


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((args.run / "resolved_config.json").read_text())
    required = {"world_size": 6, "local_batch": 3, "global_batch": 18,
                "optimizer_steps": 50000, "diffusion_steps": 100,
                "loss": "l2", "precision": "fp32"}
    mismatches = {key: {"expected": value, "actual": config.get(key)}
                  for key, value in required.items() if config.get(key) != value}
    if mismatches:
        raise RuntimeError(f"Resolved training configuration mismatch: {mismatches}")

    names = ["model050000.pt", "ema_0.9999_050000.pt", "opt050000.pt"]
    paths = [args.run / name for name in names]
    missing = [str(path) for path in paths if not path.is_file()]
    rng_paths = [args.run / f"rng_rank{rank}_050000.pt" for rank in range(6)]
    missing.extend(str(path) for path in rng_paths if not path.is_file())
    if missing:
        raise RuntimeError(f"Incomplete exact-resume checkpoint family: {missing}")
    raw = torch.load(paths[0], map_location="cpu")
    ema = torch.load(paths[1], map_location="cpu")
    optimizer = torch.load(paths[2], map_location="cpu")
    if set(raw) != set(ema) or set(optimizer) != {"optimizer", "rng"}:
        raise RuntimeError("Malformed raw/EMA/optimizer checkpoint payload")
    progress={}
    for path in sorted(args.run.glob("progress*.csv")):
        with path.open(newline="") as handle: progress[path.name]=list(csv.DictReader(handle))
    rows=[row for segment in progress.values() for row in segment]
    terminal=max(rows,key=lambda row:int(float(row["step"]))) if rows else None
    if terminal is None or int(float(terminal["step"])) != 49999 or int(float(terminal["samples"])) != 900000:
        raise RuntimeError("Training log does not end at optimizer update 50,000 / sample count 900,000")
    resume_name=config.get("resume_checkpoint") or config.get("official_args",{}).get("resume_checkpoint")
    resume={"checkpoint":resume_name}
    if resume_name:
        resume_path=Path(resume_name)
        if not resume_path.is_file(): raise RuntimeError(f"Missing resume checkpoint: {resume_path}")
        resume.update(step=int(resume_path.stem.removeprefix("model")),sha256=sha256(resume_path))

    write_json(args.output, {
        "schema_version": 1,
        "actual_optimizer_updates": 50000,
        "resolved_training_config": config,
        "checkpoints": {path.name: {"sha256": sha256(path), "bytes": path.stat().st_size}
                        for path in paths},
        "rank_rng": {path.name: sha256(path) for path in rng_paths},
        "resume": resume,
        "terminal_training_log": {"segments":{name:len(segment) for name,segment in progress.items()},"last":terminal},
        "complete": True,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
