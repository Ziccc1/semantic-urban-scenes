"""Validate archived PNGs or render/score the frozen SC-6 population separately."""
import argparse
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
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


def render(workspace, out, devices):
    check(not out.exists(), "use a new output directory")
    check(sha(RENDER) == "dc756bf669723e0adac5ddd56d62216d78922bfd7c98c20da9cebcee6798bcbb", RENDER)
    check(sha(YAML) == "95a7f5ae9bd945cafc65b387cf6085e5f93b947cab1710024f60ecdd3758c39a", YAML)
    for package, expected in PROTOCOL["versions"].items():
        check(version(package) == expected, package)
    check(len(set(devices)) == len(devices) and min(devices) >= 0, "invalid EGL devices")
    frozen = list(groups())
    out.mkdir(parents=True)

    def shard(index):
        for kind, rows in frozen:
            subprocess.run([sys.executable, "-Bu", str(RENDER), "--output", str(out / kind),
                            "--num-shards", str(len(devices)), "--shard-index", str(index),
                            "--input", *(str(workspace / r["path"]) for r in rows)], check=True,
                           env=dict(os.environ, EGL_DEVICE_ID=str(devices[index])))

    # Image verification and scoring must wait for both raw audit and all shards.
    with ThreadPoolExecutor(len(devices)) as pool:
        jobs = [pool.submit(shard, i) for i in range(len(devices))]
        actual = audit(workspace)
        for row, ref in zip(actual, (r for _, rows in frozen for r in rows), strict=True):
            check(all(str(row[k]) == ref[k] for k in ref if k != "seconds"), ref["sample_id"])
        for job in jobs:
            job.result()


def score(root, images, cpu, subset=False, streaming=False):
    import torch
    import torch_fidelity
    from torch_fidelity.datasets import ImagesPathDataset
    check(version("torch-fidelity") == "0.4.0", "torch-fidelity version")
    n = 815 if subset else 4071
    output = root / ("metrics-815-replay.json" if subset else "metrics-4071.json")
    check(not output.exists(), output)
    # Preserve the library's RGB conversion, tensor transform, sorted order and
    # batches. Allow CPU feature extraction while later PNGs are still rendering.
    class Inputs(ImagesPathDataset):
        def __init__(self, entries):
            super().__init__([r["full_png"] for r in entries])
            self.digests = torch.zeros((len(entries), 32), dtype=torch.uint8).share_memory_()

        def __getitem__(self, i):
            path = root / self.files[i]
            deadline = time.monotonic() + 1200
            while True:
                try:
                    data = path.read_bytes()
                    with Image.open(io.BytesIO(data)) as img:
                        check(img.size == (2048, 1440) and img.mode == "RGB", path)
                        rgb = img.convert("RGB")
                    break
                except OSError:
                    if not streaming or time.monotonic() >= deadline:
                        raise
                    time.sleep(1)
            self.digests[i] = torch.tensor(list(hashlib.sha256(data).digest()), dtype=torch.uint8)
            return self.transforms(rgb)

    inputs = [Inputs(rows) for _, rows in groups(subset)]
    options = dict(isc=True, fid=True, kid=True, prc=True, kid_subsets=100,
                   kid_subset_size=815, rng_seed=2020, batch_size=64)
    values = torch_fidelity.calculate_metrics(input1=inputs[0], input2=inputs[1],
                                              cuda=not cpu, **options)
    required = {"frechet_inception_distance", "kernel_inception_distance_mean",
                "inception_score_mean", "precision", "recall"}
    check(required <= values.keys(), "missing metric")
    if streaming:
        deadline = time.monotonic() + 180
        while not images.exists() and time.monotonic() < deadline:
            time.sleep(1)
    with images.open(newline="") as f:
        ledger = list(csv.DictReader(f))
    check(ledger == list(verify_images(root, False)), "render ledger mismatch")
    hashes = {row["png"]: row["png_sha256"] for row in ledger}
    for src in inputs:
        check(len(src) == n, "population")
        for name, digest in zip(src.files, src.digests.tolist()):
            check(hashes[name] == bytes(digest).hex(), name)
    report = dict(samples_per_set=n, torch_fidelity=version("torch-fidelity"), options=options,
                  selection="archived IDs re-rendered" if subset else "full sequence",
                  device="cpu" if cpu else "cuda",
                  manifest_sha256=sha(MANIFEST), images_sha256=sha(images),
                  metrics={k: float(v) for k, v in values.items()})
    with output.open("x") as f:
        f.write(json.dumps(report, allow_nan=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["archive", "render", "verify", "score"])
    parser.add_argument("--root", type=Path, required=True, help="parent of generated/ and real/")
    parser.add_argument("--workspace", type=Path, help="only for render")
    parser.add_argument("--egl-devices", type=int, nargs="+", default=[int(os.getenv("EGL_DEVICE_ID", "0"))])
    parser.add_argument("--cpu", action="store_true", help="evaluate Inception and metrics on CPU")
    parser.add_argument("--replay", action="store_true", help="re-score the original 815 IDs on new PNGs")
    parser.add_argument("--stream", action="store_true", help="overlap CPU scoring with render; require complete ledger before saving")
    args = parser.parse_args()
    root = args.root.resolve()
    images = root / "images-4071.csv"
    if args.stream:
        if args.action != "score" or not args.cpu or not root.is_dir():
            parser.error("--stream requires score --cpu on a running full render")
        score(root, images, True, subset=args.replay, streaming=True)
        return
    if args.action == "render":
        if not args.workspace:
            parser.error("render requires --workspace")
        render(args.workspace.resolve(), root, args.egl_devices)
    rows = list(verify_images(root, args.action == "archive"))
    if args.action == "archive":
        return
    if images.exists():
        with images.open(newline="") as f:
            check(list(csv.DictReader(f)) == rows, "image manifest drift")
    else:
        check(args.action != "score", "run verify first")
        temporary = images.with_suffix(".tmp")
        with temporary.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(images)
    if args.action == "score":
        score(root, images, args.cpu, args.replay)


if __name__ == "__main__":
    main()
