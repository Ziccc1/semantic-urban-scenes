#!/usr/bin/env python3
"""Merge deterministic generation shard reports after all ranks finish."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import sha256, write_json


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generation", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, required=True)
    args = parser.parse_args()
    reports = []
    for index in range(args.num_shards):
        path = args.generation / f"generation_shard_{index:02d}.json"
        if not path.is_file():
            raise RuntimeError(f"Missing generation shard report: {path}")
        report = json.loads(path.read_text())
        if report.get("num_shards") != args.num_shards or report.get("shard_index") != index:
            raise RuntimeError(f"Mismatched generation shard metadata: {path}")
        reports.append(report)
    signatures = {(report["seed_first"], report["seed_last"], report["ae_sha256"],
                   report["diffusion_sha256"]) for report in reports}
    if len(signatures) != 1:
        raise RuntimeError("Generation shards used different ranges or checkpoints")
    first, last, ae_hash, diffusion_hash = signatures.pop()
    records = sorted((sample for report in reports for sample in report["samples"]),
                     key=lambda sample: sample["seed"])
    if [sample["seed"] for sample in records] != list(range(first, last + 1)):
        raise RuntimeError("Generation shards do not cover each requested seed exactly once")
    for sample in records:
        path = args.generation / sample["path"]
        if not path.is_file() or sha256(path) != sample["sha256"]:
            raise RuntimeError(f"Missing or corrupt generated sample: {path}")
    write_json(args.generation / "generation_index.json", {
        "seed_first": first, "seed_last": last, "sample_count": len(records),
        "num_shards": args.num_shards, "ae_sha256": ae_hash,
        "diffusion_sha256": diffusion_hash, "samples": records,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
