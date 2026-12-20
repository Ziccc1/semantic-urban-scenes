"""Decode each scored PNG independently; do not alter the render or drop failures."""
import argparse
import csv
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from inventory import HERE, check


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    root = p.parse_args().root
    ledger = root / "images-4071.csv"
    with ledger.open(newline="") as f:
        images = list(csv.DictReader(f))
    check(len(images) == 8142, "incomplete ledger")

    def inspect(r):
        data = (root / r["png"]).read_bytes()
        check(hashlib.sha256(data).hexdigest() == r["png_sha256"], r["png"])
        with Image.open(io.BytesIO(data)) as img:
            check(img.size == (2048, 1440) and img.mode == "RGB", r["png"])
            return any(lo != hi for lo, hi in img.getextrema())

    report = {"ledger_sha256": hashlib.sha256(ledger.read_bytes()).hexdigest()}
    with ThreadPoolExecutor(10) as pool:
        for kind in ("generated", "real"):
            rows = [r for r in images if r["png"].startswith(kind + "/")]
            check(len(rows) == 4071, kind)
            failures = [r["sample_id"] for r, ok in zip(rows, pool.map(inspect, rows)) if not ok]
            report[kind] = dict(decoded=len(rows), flat=failures,
                                distinct_pngs=len({r["png_sha256"] for r in rows}))
            check(not failures, failures)
    (HERE / "results/pixel-audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
