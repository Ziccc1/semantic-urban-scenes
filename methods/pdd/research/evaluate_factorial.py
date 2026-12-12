"""PDD-1 domains, fixed native support denominators and factorial contrasts."""

import numpy as np
from scipy import ndimage as ndi

from fusion import ROAD
from metrics import binary_score, describe_mask, rate, road_topology, scene_scores

SMALL_AND_STRUCTURE = {
    "building": 1, "pedestrian": 4, "pole": 5, "road": ROAD, "sidewalk": 8, "vehicle": 10
}
CONTRASTS = {
    "F10-F00": {"F10": 1, "F00": -1},
    "F01-F00": {"F01": 1, "F00": -1},
    "F11-F01": {"F11": 1, "F01": -1},
    "F11-F10": {"F11": 1, "F10": -1},
    "F11-F00": {"F11": 1, "F00": -1},
    "F11-F10-F01+F00": {"F11": 1, "F10": -1, "F01": -1, "F00": 1}
}


def ratio_fields(name, stats):
    return {name: stats["value"], f"{name}_n": stats["n"], f"{name}_d": stats["d"]}


def supported_road(pred, support, domain, truth_road=None, lost=None):
    avail = support & domain
    kept = avail & pred
    d = {"supported_xyz": int(avail.sum()), "retained_supported_xyz": int(kept.sum()),
         "native_road_retention": rate(kept.sum(), avail.sum()),
         "predicted_road_without_exact_xyz_support_count": int((pred & domain & ~support).sum())}
    if truth_road is not None:
        correct, incorrect = avail & truth_road, avail & ~truth_road
        d.update(supported_in_gt_road_xyz=int(correct.sum()), supported_in_gt_nonroad_xyz=int(incorrect.sum()),
                 correct_native_road_retention=rate((pred & correct).sum(), correct.sum()),
                 wrong_native_road_retention=rate((pred & incorrect).sum(), incorrect.sum()))
    if lost is not None:
        scoped = lost & domain
        d["PDD1_fixed_lost_road_recovery"] = rate((pred & scoped).sum(), scoped.sum())
    return d


def foreground_scores(pred, truth, domain):
    s = scene_scores(pred, truth, domain)
    r = {"semantic_miou": s["semantic_miou"]["value"],
         "semantic_miou_gt_supported_classes": s["semantic_miou"]["gt_supported_classes"]}
    for name, c in {"occupancy": s["occupancy"], **{f"class_{i}": s["classes"][str(i)] for i in range(1, 11)},
                    **{k: s["classes"][str(i)] for k, i in SMALL_AND_STRUCTURE.items()}}.items():
        r.update(ratio_fields(f"{name}_iou", c["iou"]))
        r.update(ratio_fields(f"{name}_recall", c["recall"]))
        denom = c["tp"] + c["fp"]
        precision = rate(c["tp"], denom)
        if not c["gt"]:
            precision["value"] = None
        r.update(ratio_fields(f"{name}_precision", precision))
        r.update({f"{name}_{k}": c[k] for k in ("tp", "fp", "fn", "gt", "pred")})
        r[f"{name}_gt_supported"] = bool(c["gt"])
        r[f"{name}_undefined_iou_reason"] = c["iou"].get("reason")
    return r


def score_case(case, variant, grid, support, masks, coarse, s2road, valid, truth, lost, timing):
    rows, support_details = [], {}
    for name, region in masks.items():
        xyz = np.broadcast_to(region[:, :, None], grid.shape)
        domain = xyz if valid is None else xyz & valid
        xy = domain.any(axis=2)
        road = grid == ROAD
        footprint = (road & domain).any(axis=2)
        d = supported_road(road, support, domain, truth == ROAD if truth is not None else None, lost)
        support_details[name] = {"domain": "native_gt_valid" if valid is not None else "geometry_only",
                                 "domain_xyz": int(domain.sum()), **d}
        r = {"case": case, "variant": variant, "region": name,
             "eval_scope": "fine_native_valid" if valid is not None else "geometry_no_matching_gt",
             "region_xy": int(region.sum()), "domain_xyz": int(domain.sum()), "domain_xy": int(xy.sum()),
             "native_supported_xyz": d["supported_xyz"], "retained_supported_xyz": d["retained_supported_xyz"],
             "predicted_road_without_exact_xyz_support": d["predicted_road_without_exact_xyz_support_count"],
             "candidate_s2_road_xy": int((s2road & region).sum()),
             "candidate_empty_xy": int((s2road & region & ~grid.any(axis=2)).sum()),
             "candidate_s1_s2_road_xy": int((coarse & s2road & region).sum()),
             "candidate_s1_s2_empty_xy": int((coarse & s2road & region & ~grid.any(axis=2)).sum()),
             "total_fusion_ms": timing["total_ms"], "incremental_repair_ms": timing["repair_ms"]}
        for key, mask in (("coarse_road_xy_iou", coarse), ("medium_road_xy_iou", s2road)):
            r.update(ratio_fields(key, binary_score(footprint, mask, xy)["iou"]))
        for metric, result in d.items():
            if isinstance(result, dict):
                r.update(ratio_fields(metric, result))
        if truth is not None:
            r.update(foreground_scores(grid, truth, domain))
        rows.append(r)
    return rows, support_details


def quantify_changes(a, b, masks, valid, truth, candidates, allowed, geom):
    changed = a != b
    added, removed = (a == 0) & (b != 0), (a != 0) & (b == 0)
    edited = changed.any(axis=2)
    per_region = {}
    for name, region in masks.items():
        in_region = region[:, :, None]
        metrics = {"edited_xyz": int((changed & in_region).sum()), "edited_xy": int((edited & region).sum()),
                   "added_xyz": int((added & in_region).sum()), "removed_xyz": int((removed & in_region).sum()),
                   "nonzero_relabel_xyz": int((changed & in_region & ~added & ~removed).sum()),
                   "edited_existing_nonempty_base_xy": int((edited & region & a.any(axis=2)).sum()),
                   "edited_outside_S1_S2_candidate_xy": int((edited & region & ~candidates).sum()),
                   "edited_outside_treatment_eligible_xy": int((edited & region & ~allowed).sum()) if allowed is not None else None}
        if valid is not None:
            metrics["edited_valid_xyz"] = int((changed & valid & in_region).sum())
            metrics["road_added_correct_xyz"] = int((changed & valid & in_region & (b == ROAD) & (truth == ROAD)).sum())
            metrics["road_added_error_xyz"] = int((changed & valid & in_region & (b == ROAD) & (truth != ROAD)).sum())
            metrics["road_removed_correct_xyz"] = int((changed & valid & in_region & (a == ROAD) & (truth == ROAD)).sum())
            metrics["road_removed_error_xyz"] = int((changed & valid & in_region & (a == ROAD) & (truth != ROAD)).sum())
        by_class = {}
        for c, lab in SMALL_AND_STRUCTURE.items():
            gains, losses = (b == lab) & changed & in_region, (a == lab) & changed & in_region
            by_class[c] = {"gained_xyz": int(gains.sum()), "lost_xyz": int(losses.sum()),
                           "baseline_retention_of_same_label": rate(((a == lab) & ~changed & in_region).sum(),
                                                                    ((a == lab) & in_region).sum())}
            if valid is not None:
                gt = valid & (truth == lab)
                by_class[c].update(gained_correct_xyz=int((gains & gt).sum()), lost_correct_xyz=int((losses & gt).sum()))
        metrics["classes"] = by_class
        per_region[name] = metrics
    return {"regions": per_region, "changed_coordinates": describe_mask(
        changed, geom["voxel_xyz_m"], geom["origin_xyz_m"])}


def topology_diagnostic(road, truth):
    components, _ = ndi.label(truth)
    counts = np.bincount(components.ravel())[1:]
    if counts.size:
        gt = components == (counts.argmax()+1)
    else:
        gt = np.zeros_like(truth)
    fragments, _ = ndi.label(road & gt)
    sizes = np.bincount(fragments.ravel())[1:]
    return {**road_topology(road, truth), "reference_components_4": int(counts.size),
            "largest_gt_component_columns": int(gt.sum()),
            "largest_gt_component_retained_columns": rate((road & gt).sum(), gt.sum()),
            "largest_preserved_within_gt_component": rate(sizes.max(initial=0), gt.sum()),
            "retained_fragments_inside_largest_gt_component": int(sizes.size)}


def metric_specs():
    higher = ("semantic_miou", "coarse_road_xy_iou", "medium_road_xy_iou", "native_road_retention",
              "correct_native_road_retention", "PDD1_fixed_lost_road_recovery")
    specs = {k: {"unit": "fraction", "direction": "higher"} for k in higher}
    specs["wrong_native_road_retention"] = {"unit": "fraction", "direction": "lower"}
    for name in ("occupancy", *SMALL_AND_STRUCTURE, *(f"class_{i}" for i in range(1, 11))):
        specs.update({f"{name}_{k}": {"unit": "fraction", "direction": "higher"}
                      for k in ("iou", "precision", "recall")})
        for metric, direction in (("tp", "higher"), ("fp", "lower"), ("fn", "lower")):
            specs[f"{name}_{metric}"] = {"unit": "voxels", "direction": direction}
    for name in ("candidate_empty_xy", "candidate_s1_s2_empty_xy"):
        specs[name] = {"unit": "XY columns", "direction": "lower"}
    for name in ("total_fusion_ms", "incremental_repair_ms"):
        specs[name] = {"unit": "ms", "direction": "lower"}
    return specs


def factorial_effects(rows):
    specs = metric_specs()
    groups = {}
    for row in rows:
        groups.setdefault(row["case"], {}).setdefault(row["region"], {})[row["variant"]] = row
    cases = {}
    for case, regions in groups.items():
        cases[case] = {}
        for region, data in regions.items():
            cases[case][region] = {}
            for name, spec in specs.items():
                contrasts = {}
                for title, terms in CONTRASTS.items():
                    values = [data[g].get(name) for g in terms]
                    if any(v is None for v in values):
                        contrasts[title] = None
                        continue
                    delta = sum(v*c for v, c in zip(values, terms.values()))
                    result = {"delta": delta}
                    if spec["unit"] == "fraction":
                        result.update(percentage_points=delta*100, relative_percent=None)
                        if len(terms) == 2 and values[1] != 0:
                            result["relative_percent"] = delta*100/values[1]
                    contrasts[title] = result
                cases[case][region][name] = contrasts
    return {"metrics": specs, "contrast_definitions": CONTRASTS, "cases": cases}
