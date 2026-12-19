"""Recompute the PDD handoff from repository assets, without model inference."""
import argparse
from collections import Counter
import csv
import io
import json
from math import isclose
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
PDD = HERE.parent
ROOT = PDD.parents[1]
sys.path.insert(0, str(PDD))
from metrics import align_to_fine, scene_scores
from replay.replay import array
from topology import path_result

POLICIES = ("F00", "F10", "F01", "F11")
RATIOS = ("occupancy_iou", "semantic_miou", "road_iou", "road_recall")
COUNTS = ("connected", "positive", "unmatched", "broken", "false_links", "negative", "negative_unmatched")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check(ok, context):
    if not ok:
        raise ValueError(context)


def check_paper():
    # Check transcription format, not the contents of the external PDF.
    rows = read_csv(HERE / "paper_benchmark.csv")
    check(Counter(r["table"] for r in rows) == {"1": 3, "4": 3, "5": 3}, "paper rows")
    keys = {(r["table"], r["condition"], r["method"], r["scales"]) for r in rows}
    check(len(keys) == len(rows), "duplicate paper entry")
    columns = {"1": ("miou_voxel", "ma_voxel", "miou_point", "ma_point"),
               "4": ("miou_voxel", "miou_point"), "5": ("miou", "ma")}
    for r in rows:
        page = {"1": 8, "4": 9, "5": 12}[r["table"]]
        check(r["source"] == "paper" and r["dataset"] == "CarlaSC"
              and r["url"].endswith(f"#page={page}"), r)
        check(all(0 <= float(r[k]) <= 1 for k in columns[r["table"]]), r)
        check(float(r["f3d"]) > 0 and float(r["mmd"]) > 0, r)


def scores(pred, truth, valid):
    result = scene_scores(pred, truth, valid)
    occ = result["occupancy"]["iou"]
    road = result["classes"]["6"]
    return dict(valid_xyz=result["valid_xyz"], occupancy_iou_n=occ["n"],
                occupancy_iou_d=occ["d"], occupancy_iou=occ["value"],
                semantic_classes=result["semantic_miou"]["gt_supported_classes"],
                semantic_miou=result["semantic_miou"]["value"],
                road_tp=road["tp"], road_fp=road["fp"], road_fn=road["fn"],
                road_iou=road["iou"]["value"], road_recall=road["recall"]["value"])


def endpoints(pred, valid, geometry, probes, archived):
    counts = Counter()
    check(len(probes) == len(archived), "endpoint count")
    for probe, ref in zip(probes, archived, strict=True):
        expected = probe["expected"]
        result = path_result(pred == 6, valid, probe["endpoints_xy_m"], probe["bounds_xyxy_m"],
                             geometry["origin_xyz_m"], geometry["fine_xyz_step_m"])
        state = result["status"]
        check((probe["id"], expected, state) == (ref["id"], ref["expected"], ref["status"])
              and ref["reference_verified"], probe["id"])
        check(state in ("unmatched", "connected", "disconnected"), (probe["id"], state))
        counts[expected, state] += 1
    pos = sum(p["expected"] == "connected" for p in probes)
    return dict(connected=counts["connected", "connected"], positive=pos,
                unmatched=counts["connected", "unmatched"], broken=counts["connected", "disconnected"],
                false_links=counts["disconnected", "connected"], negative=len(probes) - pos,
                negative_unmatched=counts["disconnected", "unmatched"])


def measure():
    index = read_json(PDD / "replay/复算索引.json")
    probes = read_json(PDD / "provenance/PDD-3B_batch02/frozen_endpoint_annotations.json")["windows"]
    paths = read_json(PDD / "results/combined_topology_results.json")["windows"]
    source = [r for r in read_csv(PDD / "results/per_window_metrics.csv")
              if r["region"] == "all" and r["variant"] in POLICIES]
    archived = {(r["case"], r["variant"]): r for r in source}
    check(set(index["windows"]) == set(probes) == set(paths), "window IDs")
    check(len(archived) == len(source) == 20, "expected 20 distinct window-policy rows")
    rows = []
    for case, entry in index["windows"].items():
        arrays = entry["remote_arrays"]
        truth = array(ROOT, arrays["truth"])
        valid = array(ROOT, arrays["valid"]).astype(bool)
        check(valid.sum() == entry["valid_xyz"] and entry["seed"] == 20261015, case)
        for stage in ("S1", "S2", *POLICIES):
            key = {"S1": "coarse", "S2": "medium"}.get(stage, stage)
            pred = array(ROOT, arrays[key])
            if stage not in POLICIES:
                pred = align_to_fine(pred, truth.shape)
            row = dict(sample_id=case, split=entry["split"], seed=entry["seed"], variant=stage)
            row.update(scores(pred, truth, valid))
            if stage in POLICIES:
                ref = archived[case, stage]
                check(ref["split"] == entry["split"] and ref["eval_scope"] == "fine_native_valid", case)
                for k in (*RATIOS, "occupancy_iou_n", "occupancy_iou_d", "road_tp", "road_fp", "road_fn"):
                    check(isclose(row[k], float(ref[k]), rel_tol=1e-12), (case, stage, k))
                row.update(endpoints(pred, valid, index["geometry"],
                                     probes[case]["pairs"], paths[case][stage]["pairs"]))
            rows.append(row)
    return rows


def aggregate(rows):
    for split, size in (("Val", 1), ("Test", 4), ("All", 5)):
        for stage in ("S1", "S2", *POLICIES):
            group = [r for r in rows if r["variant"] == stage and split in ("All", r["split"])]
            check(len(group) == size, (split, stage))
            out = dict(split=split, variant=stage, windows=size, seed=20261015)
            out.update({k: mean(r[k] for r in group) for k in RATIOS})
            out["road_fp"] = sum(r["road_fp"] for r in group)
            for k in COUNTS:
                out[k] = sum(r[k] for r in group) if stage in POLICIES else ""
            if split == "All" and stage in POLICIES:
                check((out["positive"], out["negative"]) == (20, 6), stage)
            yield out


def check_e2():
    catalog = read_json(PDD / "e2/交接总索引.json")
    scores = read_json(ROOT / catalog["score_report"])
    rows = read_csv(ROOT / "experiments/ssd-final/results/e2_comparison.csv")
    methods = ("ssd_final", "pdd_fine_projected")
    windows = catalog["windows"]
    check(len(windows) == 4 and catalog["e2_common_domain_verified"]
          and catalog["public_evaluation_completed"], "E2 status")
    check(len(rows) == 8 and {(r["sample_id"], r["method"]) for r in rows}
          == {(c, m) for c in windows for m in methods}, "E2 sample pairs")
    for row in rows:
        case = row["sample_id"]
        record = windows[case]
        report = scores["windows"][case]
        support = report["support"]
        entry = read_json(PDD / "e2" / record["index"])
        check(record["status"] == entry["pdd_availability"] and record["status"]["common_mask_verified"]
              and record["status"]["public_evaluation_completed"], case)
        check(report["pdd_state"] == case + "/V3-reference", case)
        check(record["fine_valid_xyz"] == support["pdd_fine"], case)
        check(support["shared"] == record["projected_pdd_support_xyz"]
              == support["pdd_projected"] == support["ssd_native"]
              and support["pdd_only"] == support["ssd_only"] == 0, case)
        if "PDD_readiness" in entry:
            status = entry["PDD_readiness"]
            check(status["shared_valid_xyz"] == support["shared"]
                  and status["shared_elementwise_verified"] and status["pair_scored"], case)
        check(all(int(row[k]) == v for k, v in support.items()), case)
        for key in scores["four_window_macro"][row["method"]]:
            expected = report["common_grid_scores"][row["method"]][key]
            check(isclose(float(row[key]), expected), (case, key))
    for method in methods:
        for key, value in scores["four_window_macro"][method].items():
            check(isclose(mean(float(r[key]) for r in rows if r["method"] == method), value),
                  (method, key))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Update only the three derived PDD tables")
    args = parser.parse_args()
    check_paper()
    check_e2()
    rows = measure()
    tables = {"cross_scale.csv": [r for r in rows if r["variant"] not in POLICIES],
              "fusion_ablation.csv": [r for r in rows if r["variant"] in POLICIES],
              "reproduction.csv": list(aggregate(rows))}
    for name, records in tables.items():
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        for row in records:
            writer.writerow({k: f"{v:.10f}" if k in RATIOS else v for k, v in row.items()})
        path = HERE / name
        if args.write:
            path.write_text(buf.getvalue(), encoding="utf-8", newline="")
        else:
            check(path.read_text(encoding="utf-8-sig") == buf.getvalue(), f"Table mismatch: {name}")
        print(f"{name}: {len(records)} rows")
    print("Checked paper schema, PDD five-window metrics, 104 endpoint states and four E2 pairs.")


if __name__ == "__main__":
    main()
