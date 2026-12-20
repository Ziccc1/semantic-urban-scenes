"""Validate archived PNGs or render/score the frozen SC-6 population separately."""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

from PIL import Image

from inventory import HERE, REPO, YAML, audit, check

RENDER = REPO / "reproduction/semcity/SemCity-repro/repro/scripts/render_voxels.py"
MANIFEST = HERE / "manifest.csv"
PROTOCOL = json.loads((HERE / "config/render_protocol.json").read_text())
KINDS = ("generated", "real")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def groups(archive=False):
    with MANIFEST.open(newline="") as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == 8142, "expected 8142 volumes")
    for kind in KINDS:
        group = [r for r in rows if r["kind"] == kind]
        check(len(group) == 4071, kind)
        for i, row in enumerate(group):
            real = kind == "real"
            sample = f"08/{i:06d}" if real else f"seed-{i:04d}"
            old = i % 5 == 0 if real else i < 815
            ordinal = i // 5 if real else i
            expected = f"SemCity-repro/repro/runs/renders/{kind}/{ordinal:06d}.png" if old else ""
            check(row["full_png"] == f"{kind}/{i:06d}.png" and row["sample_id"] == sample
                  and row["archived_png"] == expected, sample)
        yield kind, [r for r in group if not archive or r["archived_png"]]


def verify_images(root, archive):
    for kind, rows in groups(archive):
        folder = root / kind
        protocol = json.loads((folder / "render_protocol.json").read_text())
        check(protocol == dict(PROTOCOL, image_count=len(rows)), folder)
        files = {f.name for f in folder.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg")}
        check(files == {f"{i:06d}.png" for i in range(len(rows))}, folder)
        for i, row in enumerate(rows):
            path = folder / f"{i:06d}.png"
            with Image.open(path) as im:
                check(im.format == "PNG" and im.mode == "RGB" and im.size == (2048, 1440), path)
                im.verify()
            yield dict(sample_id=row["sample_id"], label_sha256=row["sha256"],
                       png=str(path.relative_to(root)), png_sha256=sha(path))
        print(kind, "validated PNGs:", len(rows), flush=True)


def render(workspace, out):
    check(not out.exists(), "use a new output directory")
    check(sha(RENDER) == "dc756bf669723e0adac5ddd56d62216d78922bfd7c98c20da9cebcee6798bcbb", RENDER)
    check(sha(YAML) == "95a7f5ae9bd945cafc65b387cf6085e5f93b947cab1710024f60ecdd3758c39a", YAML)
    for package, expected in PROTOCOL["versions"].items():
        check(version(package) == expected, package)
    actual = audit(workspace)
    frozen = [r for _, rows in groups() for r in rows]
    for row, ref in zip(actual, frozen, strict=True):
        check(all(str(row[k]) == ref[k] for k in ref if k != "seconds"), ref["sample_id"])
    out.mkdir(parents=True)
    for kind, rows in groups():
        subprocess.run([sys.executable, "-B", str(RENDER), "--output", str(out / kind),
                        "--input", *(str(workspace / r["path"]) for r in rows)], check=True)


def score(root, images):
    import torch_fidelity
    check(version("torch-fidelity") == "0.4.0", "torch-fidelity version")
    output = root / "metrics-4071.json"
    check(not output.exists(), output)
    options = dict(isc=True, fid=True, kid=True, prc=True, kid_subsets=100,
                   kid_subset_size=815, rng_seed=2020, batch_size=64)
    values = torch_fidelity.calculate_metrics(input1=str(root / "generated"), input2=str(root / "real"),
                                              cuda=True, **options)
    required = {"frechet_inception_distance", "kernel_inception_distance_mean",
                "inception_score_mean", "precision", "recall"}
    check(required <= values.keys(), "missing metric")
    report = dict(samples_per_set=4071, torch_fidelity=version("torch-fidelity"), options=options,
                  manifest_sha256=sha(MANIFEST), images_sha256=sha(images),
                  metrics={k: float(v) for k, v in values.items()})
    with output.open("x") as f:
        f.write(json.dumps(report, allow_nan=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["archive", "render", "verify", "score"])
    parser.add_argument("--root", type=Path, required=True, help="parent of generated/ and real/")
    parser.add_argument("--workspace", type=Path, help="only for render")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action == "render":
        if not args.workspace:
            parser.error("render requires --workspace")
        render(args.workspace.resolve(), root)
    rows = list(verify_images(root, args.action == "archive"))
    if args.action == "archive":
        return
    images = root / "images-4071.csv"
    if images.exists():
        with images.open(newline="") as f:
            check(list(csv.DictReader(f)) == rows, "image manifest drift")
    else:
        check(args.action != "score", "run verify first")
        with images.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    if args.action == "score":
        score(root, images)


if __name__ == "__main__":
    main()
