"""Build a portable raw-volume inventory for the renderer; never combine batch scores."""
import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
BASE = json.loads((REPO / "methods/semcity/reproduction-results.json").read_text())
YAML = REPO / "reproduction/semcity/SemCity-repro/dataset/semantic-kitti.yaml"


def check(ok, name):
    if not ok:
        raise ValueError(name)


def audit(workspace):
    runs = workspace / "SemCity-repro/repro/runs"
    data = workspace / "data/dataset/sequences/08/voxels"
    old, extra = runs / "generation-paper", runs / "generation-4071-extra"
    indices = [old / "generation_index.json", *(extra / f"generation_shard_{i:02d}.json" for i in range(2))]
    generated = {}
    for i, index in enumerate(indices):
        report = json.loads(index.read_text())
        check(report["ae_sha256"] == BASE["autoencoder"]["sha256"] and
              report["diffusion_sha256"] == BASE["diffusion"]["sha256"], index)
        seeds = list(range(815)) if i == 0 else list(range(815+i-1, 4071, 2))
        check([s["seed"] for s in report["samples"]] == seeds, index)
        for r in report["samples"]:
            check(r["path"] == f"seed-{r['seed']:04d}/generated.label", r)
            generated[r["seed"]] = (index.parent / r["path"], r)
    check(set(generated) == set(range(4071)), "generation coverage")
    for ext in ("label", "invalid"):
        check({p.stem for p in data.glob("*." + ext)} == {f"{n:06d}" for n in range(4071)}, ext)
    classes = yaml.safe_load(YAML.read_text())["learning_map"]
    lut = np.full(65536, 255, dtype=np.uint8)
    for k, v in classes.items():
        lut[k] = v

    def inspect(job):
        kind, n = job
        real = kind == "real"
        path, record = (data / f"{n:06d}.label", {}) if real else generated[n]
        mask = path.with_suffix(".invalid")
        buffer = path.read_bytes()
        digest = hashlib.sha256(buffer).hexdigest()
        check(len(buffer) == 4194304 and (real or digest == record["sha256"]), path)
        check(real == mask.is_file(), mask)
        packed = mask.read_bytes() if real else b""
        check(not real or len(packed) == 262144, mask)
        labels = lut[np.frombuffer(buffer, dtype="<u2")]
        check(labels.max() < 20, path)
        if real:
            labels[np.unpackbits(np.frombuffer(packed, dtype=np.uint8)).astype(bool)] = 0
        occupied = int(np.count_nonzero(labels))
        check(occupied > 0, path)
        archived = n % 5 == 0 if real else n < 815
        ordinal = n // 5 if real else n
        if archived:
            png = runs / "renders" / kind / f"{ordinal:06d}.png"
            check(png.stat().st_size > 0, png)
        return dict(kind=kind, sample_id=f"08/{n:06d}" if real else f"seed-{n:04d}",
                    path=str(path.relative_to(workspace)), sha256=digest,
                    invalid=str(mask.relative_to(workspace)) if real else "",
                    invalid_sha256=hashlib.sha256(packed).hexdigest() if real else "",
                    occupied=occupied, seconds=record.get("elapsed_seconds", ""),
                    archived_png=str(png.relative_to(workspace)) if archived else "",
                    full_png=f"{kind}/{n:06d}.png", shape="256x256x32", axes="XYZ",
                    voxel_m="0.2", origin_m="0,-25.6,-2",
                    mapping=str(YAML.relative_to(REPO)), role="reference" if real else "unconditional",
                    display_reason="fixed first seed" if not real and n == 0 else "")

    jobs = [(kind, n) for kind in ("generated", "real") for n in range(4071)]
    rows = []
    with ThreadPoolExecutor(4) as pool:
        for row in pool.map(inspect, jobs):
            rows.append(row)
            if len(rows) % 500 == 0:
                print("Checked", len(rows), "/", len(jobs), flush=True)
    check(len({r["sha256"] for r in rows if r["kind"] == "generated"}) == 4071, "duplicate generation")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()
    rows = audit(args.workspace.resolve())
    with (HERE / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Verified", len(rows), "files; new generation seconds:",
          sum(r["seconds"] for r in rows if r["kind"] == "generated" and not r["archived_png"]))


if __name__ == "__main__":
    main()
