"""Replay frozen PDD main-seed fusions against pinned local repository assets."""
import argparse
from hashlib import sha256
import gzip
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np

FINE = (256, 256, 16)
DIRECTORY = Path(__file__).resolve().parent


def digest(data):
    return sha256(data).hexdigest()


def verified(path, expected):
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return data


def array(repo, descriptor):
    raw = gzip.decompress(verified(repo / descriptor["path"], descriptor["sha256"]))
    if digest(raw) != descriptor["decoded_sha256"]:
        raise ValueError(f"Decoded SHA-256 mismatch: {descriptor['path']}")
    values = np.frombuffer(raw, np.uint8).reshape(descriptor["shape"])
    return values.astype(descriptor["restore_dtype"], copy=False)


def npy_sha(data):
    buffer = BytesIO()
    np.save(buffer, data, allow_pickle=False)
    return digest(buffer.getvalue())


def run(repo, folder=DIRECTORY):
    index = json.loads((folder / "复算索引.json").read_text(encoding="utf-8"))
    kernel_directory = repo / "methods/pdd/research"
    for name, sha in index["kernel_sha256"].items():
        verified(kernel_directory / name, sha)
    sys.path.insert(0, str(kernel_directory))
    from fusion import (ROAD, center_clipped, coarse_road_on_fine, road_constraint,
                        support_repair, verify, verify_repair, weighted_vote)
    from metrics import coverage_count

    results = {}
    for case, row in index["windows"].items():
        if row["fixture_location"] == "repository":
            payload_path = repo / row["fixture"]
        else:
            payload_path = folder / row["fixture"]
        with np.load(BytesIO(verified(payload_path, row["fixture_sha256"])), allow_pickle=False) as fixture:
            tiles, road = fixture["tiles"], fixture["road"]
            if row["fixture_location"] == "repository":
                for key in ("coarse", "medium", "truth", "valid"):
                    assert np.array_equal(fixture[key], array(repo, row["remote_arrays"][key])), (case, key)
        s1, s2, truth, valid = (array(repo, row["remote_arrays"][key]) for key in ("coarse", "medium", "truth", "valid"))
        coverage = array(repo, row["remote_arrays"]["coverage"])
        offsets = [tuple(tile["origin_xy"]) for tile in row["tile_index"]]
        assert tiles.shape == (9, 128, 128, 16) and road.shape == FINE[:2] and road.dtype == np.bool_
        assert s1.shape == (32, 32, 4) and s2.shape == (64, 64, 8) and truth.shape == valid.shape == FINE
        assert int(valid.sum()) == row["valid_xyz"] and np.array_equal(coverage_count(tiles, offsets, FINE), coverage)
        for decoded, tile in zip(tiles, row["tile_index"], strict=True):
            assert digest(decoded.tobytes(order="C")) == tile["decoded_sha256"]
        center, owner = center_clipped(tiles, offsets)
        weighted = weighted_vote(tiles, offsets, center)[0]
        v3, v3_owner, v3_trace = support_repair(center, owner, tiles, road, False)
        verify(v3, v3_owner, center, tiles)
        support = np.zeros(FINE, bool)
        for tile, (x, y) in zip(tiles, offsets, strict=True):
            support[x:x+tile.shape[0], y:y+tile.shape[1], :] |= tile == ROAD
        verify_repair(center, v3, road, v3_trace, support)
        candidate = coarse_road_on_fine(s1, FINE) & road
        results[case] = {}
        for policy, prediction in (("F00",center),("F10",weighted),("F01",center),("F11",weighted),("V3-reference",v3)):
            if policy in ("F01","F11"):
                output, _, trace = road_constraint(prediction, tiles, offsets, s1, road, enabled=True)
                verify_repair(prediction, output, candidate, trace, support)
            else:
                output = prediction
            sha = npy_sha(output)
            assert sha == row["expected_output_npy_sha256"][policy], (case, policy, sha)
            assert np.array_equal(output, array(repo, row["remote_arrays"][policy])), (case, policy)
            results[case][policy] = sha
    return results


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--repo", required=True, type=Path, help="Team checkout with merged PDD assets")
    args.add_argument("--output", type=Path, help="Optional path for the CPU hash verification report")
    opts = args.parse_args()
    report = json.dumps(run(opts.repo.resolve()), indent=2) + "\n"
    if opts.output:
        opts.output.write_text(report, encoding="utf-8")
    print(report, end="")
