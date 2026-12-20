"""Build a local-only SC-5 raw bundle. Never publish SemanticKITTI labels to Git."""
import argparse
import csv
import hashlib
import json
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    ws = args.workspace.resolve()
    data, runs = ws / "data/dataset/sequences", ws / "SemCity-repro/repro/runs"
    plan = json.loads((HERE / "config/overlap.json").read_text())
    paths = {}
    for t in plan["tasks"]:
        for k in ("condition", "invalid"):
            paths[data / t[k]] = t[k + "_sha256"]
    with (HERE / "metrics.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            for k in ("edit_a", "a_then_b", "direct_b"):
                paths[runs / r[k]] = r[k + "_sha256"]
            for k in ("mask_a", "mask_b"):
                paths[runs / r[k]] = None
            paths[(runs / r["edit_a"]).with_name("run.json")] = None
    if len(paths) != 48 + 288*2 + 72 + 96*2 + 288:
        raise ValueError("incomplete paired file set")
    hashes = []
    with zipfile.ZipFile(args.output, "x", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path, expected in sorted(paths.items()):
            name = path.resolve().relative_to(ws).as_posix()
            raw = path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if expected and expected != digest:
                raise ValueError(name)
            z.writestr("semcity/" + name, raw)
            hashes.append(f"{digest}  {name}\n")
        z.writestr("semcity/SHA256SUMS", "".join(hashes))
    with zipfile.ZipFile(args.output) as z:
        if z.testzip() is not None:
            raise ValueError("archive CRC mismatch")
    print(len(paths), "files verified, bytes:", args.output.stat().st_size)


if __name__ == "__main__":
    main()
