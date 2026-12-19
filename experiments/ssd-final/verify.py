"""Build from archived predictions or verify the handoff on CPU. No model inference."""
import argparse
import csv
import hashlib
import json
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SSD = ROOT / "methods/scene-scale-diffusion"
RESULT = SSD / "results/structure-consistency"
OUT = Path("outputs/scene-scale-diffusion")
SC = OUT / "structure-consistency"
sys.path.insert(0, str(SSD))
from evaluate_structure import road_path, read_run
from score_e2_four_windows import CLASSES, WINDOWS, score, read_json

VARIANTS = ("original-100", "random-50", "sector-50", "random-25", "sector-25")
FILES = ("observation.npy", "prediction.npy", "ground_truth.npy", "valid_mask.npy", "run.json")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def archive(name):
    return read_json(RESULT / (name + ".json"))


def runs():
    for item in read_json(RESULT.parent / "completion-five-summary.json")["frames"]:
        case = item["sequence"] + "-" + item["frame"]
        key = case.lower().replace("_", "-")
        yield "fixed5", case, 42, "original-100", OUT / ("completion-" + key)
        for level in ("50", "25"):
            yield "fixed5", case, 42, "random-" + level, OUT / "completion-density" / key / level
            yield "fixed5", case, 42, "sector-" + level, SC / "sector" / key / level
    for case in archive("town10-seed-audit")["road_connectivity"]["records"]:
        for seed in (42, 43, 44):
            folder = SC / "town10-confirmation" if seed == 42 else SC / "town10-seed-repeats" / f"seed-{seed}"
            for variant in VARIANTS:
                yield "seed", case, seed, variant, folder / case / variant
    for case in archive("town07-endpoint-annotations"):
        for variant in VARIANTS[:2]:
            yield "exposure", case, 42, variant, SC / "town07-endpoint-reference" / case / variant
    for town in ("town07", "town10"):
        for pair in archive(town + "-endpoint-exposure-manifest")["comparisons"]:
            case = pair["window"]
            for arm in ("both_visible", "one_blocked"):
                variant = "offset-" + str(pair[arm]["offset_deg"])
                yield "exposure", case, 42, variant, SC / (town + "-endpoint-exposure") / case / variant
    for item in archive("carlaocc-ssd-results")["windows"]:
        case = item["sequence"] + "-" + item["frame"]
        for variant in VARIANTS:
            yield "external", case, 42, variant, SC / "carlaocc-ssd-pilot" / case / variant
    for case, (_, folder) in WINDOWS.items():
        yield "e2", case, 42, "original-100", SC / folder / "original-100"


def inputs():
    for *_, folder in runs():
        for name in FILES:
            yield folder / name, ROOT / folder / name
    for sequence in ("Light", "Medium", "Heavy"):
        path = Path(f"data/carlasc-cartesian-index/Town10_{sequence}-frames.json")
        yield path, ROOT / path
    for case, (dataset, _) in WINDOWS.items():
        for name in ("frame.json", "params.json", "ground_truth.label", "eval_counts.bin"):
            path = Path("data") / dataset / case / name
            yield path, ROOT / path
    mask = Path("data/carlasc-e2/Town07_Heavy-000000-fine/000000.bin")
    yield mask, ROOT / mask
    yield Path("config/ssd.yaml"), ROOT.parent / "scene-scale-diffusion-upstream/datasets/carla.yaml"
    yield Path("config/pdd.yaml"), ROOT / "outputs/pdd-official-source/Tools/data_process/carla.yaml"


def summarize(matrix):
    tp = np.diag(matrix)
    union = matrix.sum(0) + matrix.sum(1) - tp
    occupied = int(matrix[1:, 1:].sum())
    any_occupied = int(matrix.sum() - matrix[0, 0])
    iou = np.divide(tp, union, out=np.full(11, np.nan), where=union > 0)
    return dict(valid_voxels=int(matrix.sum()), occupancy_intersection=occupied,
                occupancy_union=any_occupied, occupancy_iou=occupied / any_occupied,
                road_intersection=int(tp[6]), road_union=int(union[6]), road_iou=iou[6],
                miou_with_free=np.nanmean(iou), miou_nonfree=np.nanmean(iou[1:]),
                classes_nonfree=int((union[1:] > 0).sum()))


def compute(folder, case, seed, variant):
    data = read_run(folder)
    run = data["run"]
    frame = run["frame"]
    actual = frame["scene"].split("/")[-2] + "-" + frame["frame"]
    require(actual == case and run["seed"] == seed and run["diffusion_steps"] == 100
            and run["batch_size"] == 1 and run["checkpoint"] == "conditional_discrete_diffusion.tar", folder)
    kind, number = variant.split("-")
    percent = 50 if kind == "offset" else int(number)
    require(run.get("observation_percent", 100) == percent, folder)
    if percent < 100:
        require(run["thinning_seed"] == 0 and run.get("observation_pattern", "random") ==
                ("sector" if kind == "offset" else kind), folder)
    if kind == "offset":
        require(run["sector_offset_deg"] == int(number), folder)
    obs, pred, gt, valid = (data[k] for k in ("observation", "prediction", "target", "valid"))
    require(all(a.shape == (128, 128, 8) for a in (obs, pred, gt, valid)), folder)
    require(int(obs.sum()) == run["observed_occupied_voxels"] and valid.sum() == run["valid_voxels"], folder)
    require(all(a[valid].min() >= 0 and a[valid].max() <= 10 for a in (gt, pred)), folder)
    matrix = np.bincount(gt[valid].astype(int) * 11 + pred[valid], minlength=121).reshape(11, 11)
    scores = summarize(matrix)
    for key, source in (("occupancy_iou", "occupancy_iou"), ("miou_nonfree", "semantic_miou")):
        require(np.isclose(scores[key], run[source], atol=1e-10, rtol=0), f"{folder} {key}")
    return data, matrix, scores


def endpoint_rows(root, registry):
    rows = []
    seed_records = archive("town10-seed-audit")["road_connectivity"]["records"]
    for town in ("town07", "town10"):
        results = archive(town + "-endpoint-exposure-results")
        for item in results["paired_results"]:
            case, pair = item["window"], item["pair"]
            if "endpoints" in item:
                start, end, bounds, _ = item["endpoints"]
            else:
                record = seed_records[case][pair]
                start, end, bounds = record["start_xy"], record["end_xy"], record["bounds_xyxy"]
            original = registry[case, 42, "original-100"]
            require(sha(root / original / "observation.npy") == item["input_sha256"], case)
            for arm, expected in item["conditions"].items():
                variant = "random-50" if arm == "random" else "offset-" + str(item[arm]["offset_deg"])
                path = registry[case, 42, variant]
                data = read_run(root / path)
                def trace(label):
                    road = ((data[label] == 6) & data["valid"]).any(axis=2)
                    return road_path(road, start, end, bounds)
                require(trace("target")["status"] == "connected", pair)
                outcome = trace("prediction")
                require(all(expected[k] == v for k, v in outcome.items())
                        and data["observation"].sum() == expected["retained_hits"], (case, pair, arm))
                rows.append(dict(sample_id=case, pair=pair, arm=arm, seed=42, variant=variant,
                                 start_xy=json.dumps(start), end_xy=json.dumps(end), bounds=json.dumps(bounds),
                                 retained_hits=expected["retained_hits"], **outcome, path=path.as_posix()))
        for arm, expected in results["by_condition"].items():
            counts = Counter(r["status"] for r in rows if r["sample_id"].lower().startswith(town)
                             and r["arm"] == arm)
            require(counts == Counter(expected), (town, arm))
    return rows


def evaluate(root, dest):
    registry, rows, manifest, classes = {}, [], [], []
    totals = {v: np.zeros((11, 11), dtype=np.int64) for v in VARIANTS}
    references, observed = {}, {}
    for group, case, seed, variant, path in runs():
        key = case, seed, variant
        if key in registry:
            require(registry[key] == path, key)
            continue
        registry[key] = path
        data, matrix, scores = compute(root / path, case, seed, variant)
        run = data["run"]
        obs = data["observation"]
        if case not in references:
            require(variant == "original-100", case)
            references[case] = data
        ref = references[case]
        for name in ("valid", "target"):
            require(np.array_equal(data[name], ref[name]), key)
        percent = run.get("observation_percent", 100)
        require(not (obs & ~ref["observation"]).any()
                and obs.sum() == ref["observation"].sum() * percent // 100, key)
        require(np.array_equal(observed.setdefault((case, variant), obs), obs), key)
        split = "external" if group == "external" else run["frame"]["scene"].split("/")[1]
        info = dict(sample_id=case, split=split, cohort=group, variant=variant, seed=seed)
        rows.append(dict(**info, hits=int(obs.sum()), **scores, elapsed_s=run["elapsed_s"],
                         valid_region="crop" if group == "external" else "counts>0", failure=""))
        manifest.append(dict(**info, **{f.split(".")[0]: (path / f).as_posix() for f in FILES},
                             shape="128 128 8", axes="XYZ", voxel_m="0.4 0.4 0.375",
                             origin_m="-25.6 -25.6 -2", labels="config/ssd.yaml",
                             display={"fixed5":"同帧等量缺测", "e2":"跨方法对照", "external":"外部验证",
                                      "seed":"种子复核", "exposure":"端点遮挡"}[group]))
        if group == "fixed5":
            totals[variant] += matrix
        for i, label in enumerate(CLASSES):
            inter = matrix[i, i]
            union = matrix[i].sum() + matrix[:, i].sum() - inter
            classes.append(dict(**info, label=label, intersection=inter, union=union,
                                iou=inter / union if union else ""))
    seed_paths = []
    for case, pairs in archive("town10-seed-audit")["road_connectivity"]["records"].items():
        for pair, info in pairs.items():
            for seed, variants in info["runs"].items():
                for variant, expected in variants.items():
                    path = registry[case, int(seed), variant]
                    sample = read_run(root / path)
                    road = ((sample["prediction"] == 6) & sample["valid"]).any(axis=2)
                    outcome = road_path(road, info["start_xy"], info["end_xy"], info["bounds_xyxy"])
                    require(outcome == expected, (case, seed, pair, variant))
                    seed_paths.append(dict(sample_id=case, pair=pair, seed=seed, variant=variant,
                                           reference=info["reference"]["status"], **outcome))
    table(dest / "results/seed_paths.csv", seed_paths)
    table(dest / "manifest.csv", manifest)
    table(dest / "metrics.csv", rows)
    results = dest / "results"
    table(results / "class_counts.csv", classes)
    table(results / "endpoint_connectivity.csv", endpoint_rows(root, registry))
    for group, name in (("seed", "seed_stability"), ("external", "carlaocc"), ("fixed5", "completion")):
        table(results / (name + ".csv"), [r for r in rows if r["cohort"] == group])
    pooled = []
    for variant, matrix in totals.items():
        scores = summarize(matrix)
        old = archive("metrics")["pooled"][variant.replace("-100", "")]
        require(np.isclose(scores["road_iou"], old["classes"]["road"]["all"]["iou"]), variant)
        pooled.append(dict(variant=variant, **scores, road_drop_pp=100*(pooled[0]["road_iou"] -
                           scores["road_iou"]) if pooled else 0))
    table(dest / "benchmark/reproduction.csv", pooled)
    differences = []
    for case in sorted({r["sample_id"] for r in rows if r["cohort"] == "fixed5"}):
        roads = {r["variant"]: r["road_iou"] for r in rows if r["sample_id"] == case}
        for level in ("50", "25"):
            base, random, sector = roads["original-100"], roads["random-"+level], roads["sector-"+level]
            differences.append(dict(sample_id=case, retained_pct=level, road_original=base, road_random=random,
                                    road_sector=sector, random_drop_pp=(base-random)*100,
                                    sector_drop_pp=(base-sector)*100, sector_minus_random_pp=(sector-random)*100))
    table(results / "missing_observation.csv", differences)
    samples = []
    for traffic in ("Light", "Medium", "Heavy"):
        scene = "Town10_" + traffic
        frames = read_json(root / f"data/carlasc-cartesian-index/{scene}-frames.json")["frames"]
        require(len(set(frames)) == len(frames) == 1800, scene)
        for frame in frames:
            case = scene + "-" + frame
            samples.append(dict(sample_id=case, fixed5=(case, 42, "original-100") in registry and
                                any(r["sample_id"] == case and r["cohort"] == "fixed5" for r in rows)))
    require(sum(r["fixed5"] for r in samples) == 5, "fixed five")
    table(results / "town10_inventory.csv", samples)
    sources = dict(inputs())
    e2 = score(root, sources[Path("config/ssd.yaml")], sources[Path("config/pdd.yaml")])
    require(json.loads(json.dumps(e2)) == archive("e2-four-window-scores"), "E2 mismatch")
    comparison = []
    for case, window in e2["windows"].items():
        for method in e2["four_window_macro"]:
            entry = window["common_grid_scores"][method]
            comparison.append(dict(sample_id=case, method=method, **window["support"],
                                   **{k:entry[k] for k in e2["four_window_macro"][method]}))
    table(results / "e2_comparison.csv", comparison)
    print(len(rows), "runs verified, all four E2 scores reproduced")


def read_table(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_tables():
    rows = read_table("results/completion.csv")
    for total in read_table("benchmark/reproduction.csv"):
        group = [r for r in rows if r["variant"] == total["variant"]]
        require(len(group) == len({r["sample_id"] for r in group}) == 5, total["variant"])
        for metric in ("occupancy", "road"):
            for suffix in ("_intersection", "_union"):
                key = metric + suffix
                require(sum(int(r[key]) for r in group) == int(total[key]), key)
            ratio = int(total[metric + "_intersection"]) / int(total[metric + "_union"])
            require(np.isclose(ratio, float(total[metric + "_iou"])), metric)
    pairs = read_table("results/endpoint_connectivity.csv")
    for town in ("town07", "town10"):
        for item in archive(town + "-endpoint-exposure-results")["paired_results"]:
            for arm, expected in item["conditions"].items():
                hits = [r["status"] for r in pairs if r["sample_id"] == item["window"]
                        and r["pair"] == item["pair"] and r["arm"] == arm]
                require(hits == [expected["status"]], (item["pair"], arm))
    e2 = archive("e2-four-window-scores")
    for row in read_table("results/e2_comparison.csv"):
        expected = e2["windows"][row["sample_id"]]["common_grid_scores"][row["method"]]
        for key in e2["four_window_macro"][row["method"]]:
            require(np.isclose(float(row[key]), expected[key]), key)
    print("Five-frame ratios, endpoint states and E2 tables verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tables", action="store_true", help="Verify published tables without raw data")
    mode.add_argument("--build", action="store_true", help="Rebuild from local archived runs")
    args = parser.parse_args()
    if args.tables:
        check_tables()
        return
    checkfile = HERE / "raw/checksums.json"
    checks = {"files": {p.as_posix(): sha(source) for p, source in dict(inputs()).items()}}
    if not args.build:
        require(checks == read_json(checkfile), "Local input hashes differ from the recorded inventory")
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        dest = Path(tmp)
        evaluate(ROOT, dest)
        for path in dest.rglob("*.csv"):
            target = HERE / path.relative_to(dest)
            if args.build:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
            else:
                require(target.read_text("utf-8-sig") == path.read_text("utf-8-sig"), target)
        if args.build:
            checkfile.parent.mkdir(parents=True, exist_ok=True)
            checkfile.write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    print(len(checks["files"]), "local files verified")


if __name__ == "__main__":
    main()
