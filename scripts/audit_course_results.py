"""Rebuild the PrITTI evidence supplement from local caches, or check the portable results."""
import argparse
import hashlib
import html
import json
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs"
OUT = DOC / "results"
PR = ROOT / "outputs/pritti-feedback"
SSD = ROOT / "methods/scene-scale-diffusion/results"
PDD = ROOT / "experiments/pdd-final"
SC = ROOT / "methods/semcity"
MODES = ("direct", "gated", "display_only", "feedback")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check(ok, detail):
    if not ok:
        raise ValueError(f"Evidence mismatch: {detail}")


def inputs(path, seed):
    d = read(path / "input.json")
    check((d["timesteps"], d["guidance"], d["label"], d["seed"]) == (250, 4., 1, seed), path)
    check(Path(d["diffusion_checkpoint"]).name == "ldm_b", path)
    check(d["checkpoint_signature"][0][0] == "lvae.ckpt", path)
    return d


def measure(folder, sample_id, mode, base_seed, target_steps, hero=False):
    """Check BOTH metrics from the native grid and compare to saved route."""
    import numpy as np
    from scipy.ndimage import label
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    d = read(folder / "summary.json")
    check((d["sample_id"], d["strategy"], d["seed"], d["target_steps"]) ==
          (sample_id, mode, base_seed, target_steps), folder)
    with np.load(folder / "trajectory.npz", allow_pickle=False) as z:
        road, route = z["road"], z["route"]
    valid = np.isfinite(road)
    h, w = valid.shape
    steps = d["steps"]
    done = [s for s in steps if s["status"] == "complete"]
    check(w == 256 and h == 256 + len(done)*128, folder)
    check((d["status"] == "complete") == (len(done) == d["target_steps"]), folder)
    for step_number, s in enumerate(steps, 1):
        check(s["step"] == step_number, folder)
        if hero and s["step"] == 1:  # Shared pilot, no new draw
            check(s["diffusion_calls"] == 0 and s["source"] == "verified_pilot_2964", folder)
            continue
        limit = 1 if d["strategy"] == "direct" else (4 if hero else 3)
        check(1 <= len(s["attempts"]) == s["diffusion_calls"] <= limit, folder)
        for i, a in enumerate(s["attempts"]):
            seed = d["seed"] + s["step"] - 1 + 10000*i
            check(a["seed"] == seed, folder)
            values = inputs(folder / f"step-{s['step']:02d}/attempt-{i}", seed)
            check(values["condition"] == s["condition"], folder)

    # Identical start to feedback_geometry.route, on the original 64 m block.
    starts = np.argwhere(valid[-256:])
    r, c = starts[np.argmin(np.square(starts-(255, 128)).sum(axis=1))]
    r += h-256
    regions, _ = label(valid)
    bev = float((h - np.nonzero(regions == regions[r,c])[0].min()) * .25)
    ids = np.full(road.shape, -1, dtype=np.int32)
    ids[valid] = np.arange(valid.sum())
    src, dst = [], []
    for axis in (0,1):
        vals, idx = (np.moveaxis(a, axis, 0) for a in (road, ids))
        with np.errstate(invalid="ignore"):
            ok = np.abs(vals[1:] - vals[:-1]) <= .35
        src.append(idx[:-1][ok])
        dst.append(idx[1:][ok])
    u, v = np.concatenate(src), np.concatenate(dst)
    graph = coo_matrix((np.ones(u.size,dtype=np.int8),(u,v)), shape=(valid.sum(),)*2)
    _, group = connected_components(graph, directed=False)
    zmax = float((h - np.nonzero(valid)[0][group == group[ids[r,c]]].min()) * .25)
    check(zmax <= bev and zmax == float(route[-1,0]), folder)
    if done:
        check(done[-1]["reachable_x_m"] == zmax, folder)
    return dict(steps=len(done), plane_x=bev, height_x=zmax, calls=sum(s["diffusion_calls"] for s in steps),
                written=[s["step"] for s in steps if s.get("feedback",{}).get("accepted")],
                first_condition=steps[0].get("condition"))


def local_evidence():
    import sys
    sys.path.insert(0, str(ROOT / "methods/pritti"))
    from feedback_evaluation import external_accept, replay

    screen = read(PR / "screen-100.json")
    check(screen["seed_for_selection"] == 208, "screen selection seed")
    cases = screen["cases"]
    check(len({c["id"] for c in cases}) == len(cases) == 100, "screen-100")
    paired = []
    for case in cases:
        folder = PR / "screen" / case["id"]
        d = read(folder / "screen.json")
        inputs(folder / "first", 0)
        check(d["sample_id"] == case["id"] and d["triggered"] == (d["initial"]["longest_missing_run_m"] >= 1), folder)
        check(case["source"].split("/")[1] == "train" and case["seeds"] == [0], case["source"])
        if not d["triggered"]:
            continue
        pool = d["candidates"]
        order = [(m, n*10000) for m in ("narrow","current","wide") for n in (1,2,3)]
        check([(a["mask"],a["seed"]) for a in pool] == order, folder)
        for i, a in enumerate(pool,1):
            inputs(folder / f"candidate-{i:02d}", a["seed"])
        u = d["unet"]
        eligible = u["adopted"] and not u["protected_changes"] and not u["new_building_overlap"]
        unet_pass = eligible and external_accept(dict(seam=u["after"], retention=dict(
            protected_class_change_rate=0., protected_height_p95_m=0.)))
        selected = any(a["selected"] and external_accept(a) for a in pool)
        paired.append(dict(id=d["sample_id"], block=d["space_block"], rule=d["rule"]["adopted"],
                           unet=u["adopted"], unet_pass=unet_pass, diffusion_pass=selected,
                           passing_candidates=[a["id"] for a in pool if external_accept(a)],
                           budget_pass=[r["extra_budget"] for r in replay(d["sample_id"], pool)
                                        if r["current_choice_passes_review"]]))
    check(len(paired)==read(PR/"screen-summary/summary.json")["paired_fixed_nine"], "paired")
    result = {"screen_sources":[c["source"] for c in cases], "paired":paired}
    for root, parts in [("rollouts",("first","additional","repeat")), ("rollouts-long",("long",))]:
        group = {}
        for part in parts:
            manifest = read(PR / f"rollout-{part}.json")
            for row in manifest["cases"]:
                for seed in row["seeds"]:
                    key = f"{row['id']}/{seed}"
                    check(key not in group, key)
                    folders = {m:PR / root / row["id"] / f"{m}-{seed}" for m in MODES}
                    variants = {m:measure(folders[m], row["id"], m, seed, manifest["steps"]) for m in MODES}
                    hashes = [s.pop("first_condition") for s in variants.values()]
                    check(all(hashes), key)
                    first = [read(f/"step-01/attempt-0/input.json") for f in folders.values()]
                    same = len(set(hashes)) == 1
                    check(same == all(x == first[0] for x in first), key + " input metadata")
                    group[key] = dict(same_condition=same, **variants)
        result[root] = group
    result["hero2964"] = {m:measure(PR/"hero-2964-5step"/m, "2964", m, 0, 5, hero=True)
                          for m in ("direct","feedback")}
    result["long_gap"] = read(ROOT/"outputs/pritti-road-repair/long-gap-test/results.json")["by_kind"]["long_oblique_gap"]
    result["graph"] = read(PR/"road-graph-paired-200/summary.json")
    model = read(ROOT/"outputs/pritti-road-repair/model/synthetic_metrics.json")
    result["unet"] = {k:model[k] for k in ("config","parameter_count","selected_epoch","selected_threshold")}
    return result


def check_rollouts(group):
    """Guard the fixed-seed and matched-input statements in the report."""
    by_seed = {s:{k.split("/")[0] for k in group if k.endswith("/"+s)} for s in ("0","73","314")}
    check(len(group) == 64 and len(by_seed["0"]) == 40 and len(by_seed["73"]) == 12
          and by_seed["73"] == by_seed["314"] <= by_seed["0"], "rollout seeds")
    fixed = [r for k,r in group.items() if k.endswith("/0")]
    for batch, costs, matches, heights in (
        (fixed, [200,213,213,213], 17, [4,4,4,4]),
        (list(group.values()), [320,358,358,358], 25, [5,4,4,4])
    ):
        check([sum(r[m]["calls"] for r in batch) for m in MODES] == costs, "rollout calls")
        matched = [r for r in batch if r["same_condition"]]
        check(len(matched) == matches, "matched inputs")
        check([sum(r[m]["height_x"] == 224 for r in matched) for m in MODES] == heights,
              "matched inputs, height-constrained reach")
    for key, target, expected in (("steps",5,[40,14,14,14]), ("plane_x",224,[12,13,13,13]),
                                  ("height_x",224,[7,12,12,12])):
        check([sum(r[m][key] == target for r in fixed) for m in MODES] == expected, "seed 0 " + key)
    check(all(len({r[m]["height_x"] == 224 for m in MODES[1:]}) == 1 for r in group.values()),
          "gated success sets")
    check(sum(r["direct"]["height_x"] == r["gated"]["height_x"] == 224
              for r in fixed if r["same_condition"]) == 3, "joint successes")


def report_rows(evidence):
    # Label, population and unit, reference, measurement. No cross-task average.
    rows = []
    add = lambda *cells: rows.append(cells)
    settings = read(SSD/"completion-five-summary.json")["settings"]
    for seed in (44, 7392, 42):
        run = settings if seed == 42 else read(ROOT/f"examples/scene-scale-diffusion/carla-seed-{seed}/source/run.json")
        weight = ("conditional_" if seed == 42 else "") + "discrete_diffusion.tar"
        check((run["seed"], run["diffusion_steps"], run["batch_size"], run["checkpoint"]) ==
              (seed, 100, 1, weight), "SSD")
    s = read(SSD/"completion-five-occupancy-comparison.json")
    check(s["frame_count"] == 5, "SSD frame count")
    a,b = [s["pooled"][k]["iou"] for k in ("lidar_only","completion")]
    add("SSD · 稀疏补全", "Town10 五帧合并，占据 IoU", f"LiDAR {a:.2%}", f"补全 {b:.2%}")
    s = read(SSD/"structure-consistency/metrics.json")["pooled"]
    a,b = [s[k]["original_occupancy"]["iou"] for k in ("random-50","sector-50")]
    add("SSD · 缺测方式", "五帧保留 50% 观测，占据 IoU", f"随机 {a:.2%}", f"连续扇区 {b:.2%}")

    runs = read(PDD/"provenance/formal_run_receipts.json")
    check(len(runs)==5, "PDD")
    for window, run in runs.items():
        for stage in ("s2","s3"):
            cfg = read(PDD/f"provenance/formal_configs/{window}/{stage}.json")
            check(cfg["diffusion_steps"] == 100 and run["stages"][stage]["seed"] == 20261015, window)
            check(cfg["batch_size"] == 1 and Path(cfg["resume_path"]).name ==
                  f'infere_{cfg["prev_stage"]}_to_{cfg["next_stage"]}.tar', window)
            if stage == "s3":
                check(cfg["tile_seed"] == 22261015, window)
    p = read(PDD/"results/recomputed_statistics.json")
    check(set(runs)==set(p["formal_paired"]), "PDD sample IDs")
    def pdd_cell(m):
        a = p["formal_topology"][m]["connectivity_success"]
        return f'{m} {p["formal_road_macro"][m]:.2%} · {a["n"]}/{a["d"]}'
    add("PDD · 固定九块融合", "五组道路 IoU 均值 · 应连通端点", pdd_cell("F00"), pdd_cell("F11"))
    e = read(SSD/"structure-consistency/e2-four-window-scores.json")
    check(len(e["windows"]) == 4, "E2")
    def e2_cell(name, key):
        m = e["four_window_macro"][key]
        return f'{name} {m["occupancy_iou"]:.2%} · {m["road_iou"]:.2%}'
    add("E2 · 同窗异输入", "四窗等权，占据 IoU · 道路 IoU", e2_cell("SSD","ssd_final"), e2_cell("PDD","pdd_fine_projected"))

    config = read(ROOT/"reproduction/semcity/SemCity-repro/repro/configs/semkitti-paper.json")
    diff = config["diffusion"]
    check((config["seed"], diff["optimizer_steps"], diff["ema"], diff["precision"]) ==
          (2024, 50000, .9999, "fp32"), "SemCity training configuration")
    check(config["diffusion"]["steps"]==100 and config["inpainting"]["repaint_resamplings"]==5
          and config["inpainting"]["repaint_jump_size"]==20, "SemCity")
    folder = SC/"results/local-editing"
    u,v = [read(folder/f"sc{i}-per-output.json") for i in (2,3)]
    ids = lambda rs: {(r["sample_id"], r["mask_id"], r["seed"]) for r in rs}
    check(len(u)==len(v)==len(ids(u))==360 and ids(u)==ids(v) and {r["seed"] for r in u}=={0,1,2}, "SC-2/3")
    check(all(r["raw_outside_changes"]==0 for r in u+v), "SC-2/3 protection")
    check(all(r["raw_outside_changes_before_restore"]>0 for r in u), "SC-2 before restore")
    a,b = [mean(i["occupancy_iou_inside"] for i in rows_) for rows_ in (u,v)]
    add("SemCity · 边界修正", "60 窗 × 2 掩码 × 3 种子，区内占据 IoU", f"原版 {a:.2%}", f"近邻填空 {b:.2%}（{(b-a)*100:+.2f} 个百分点）")
    pairs = read(folder/"sc4-per-pair.json")
    check(len(pairs)==72 and {(i["seed_a"],i["seed_b"]) for i in pairs}=={(0,100),(1,101),(2,102)}, "SC-4")
    overlap = [i for i in pairs if i["edit_relation"]=="overlap"]
    check(len(overlap)==36, "SC-4 overlap")
    a,b = [mean(r[f"{k}_semantic_miou_in_b"] for r in overlap) for k in ("direct","sequential")]
    add("SemCity · 半重叠编辑", "12 窗 × 3 种子对，B 区语义 mIoU", f"直接 B {a:.2%}", f"A 后 B {b:.2%}（{(b-a)*100:+.2f} 个百分点）")

    synth = read(OUT/"unet-expanded-test.json")["summary"]
    model = evidence["unet"]
    cfg = model["config"]
    check((model["parameter_count"], model["selected_threshold"], cfg["seed"], cfg["width"], cfg["epochs"],
           cfg["batch"], cfg["learning_rate"], cfg["loss"]) ==
          (66997, .60, 51, 12, 16, 12, .001, "masked BCE + Dice"), "U-Net configuration")
    add("PrITTI · 合成缺损", "2,000 窗，编辑区道路 IoU · 误补格", *[
        f'{label} {synth[k]["edit_iou"]:.2%} · {synth[k]["false_added"]:,}' for label,k in (("规则","rule"),("U-Net","bce-dice-51"))])
    old = read(DOC/"pritti-evidence/pritti-outpaint/batch-100/state.json")["samples"]
    check(len({k.split("/")[0] for k in old})==9 and all("/val/" in k for k in old), "old sample sources")
    for key, v in old.items():
        first = v["screen"]["steps"][0]
        check(first["first_seed"]==0 and first["calls"]==1 and
              (first["first"]["longest_missing_run_m"] >= 1) == (v["repair"]["status"] == "done"), key)
    road = [i["screen"]["steps"][0]["first"] for i in old.values()]
    n = sum(i["crossing_columns"]+i["missing_columns"]>0 for i in road)
    repair = [v["repair"]["steps"] for v in old.values() if v["repair"].get("steps")]
    check((len(old),n,len(repair)) == (100,81,17), "historical screen")
    check(all(len(seq)==2 for seq in repair) and
          [sum(seq[j]["calls"] for seq in repair) for j in (0,1)] == [170,35], "old per-step calls")
    for seq in repair:
        for j,i in enumerate(seq):
            check(i["first_seed"]==j and i["calls"]==len(i["candidates"])+1, "historical budget")
            if i["candidates"]:
                order = [(m, j+n*10000) for m in ("narrow","current","wide") for n in (1,2,3)]
                check([(x["mask"],x["seed"]) for x in i["candidates"]]==order, "historical grid")
    a,b = [sum(x[0][k]["missing_columns"] for x in repair) for k in ("first","final")]
    adopted = sum(x[0]["adopted_retry"] for x in repair)
    add("PrITTI · 旧批开发", f"100 帧中 {n} 帧有路，{len(repair)} 帧触发", f"首步缺失 {a} 列", f"采用 {adopted}/17，剩 {b} 列")
    new = evidence["paired"]
    sources = evidence["screen_sources"]
    check(len(set(sources))==len(sources)==100 and not set(old).intersection(sources), "new screen")
    check(Counter(x.rsplit("/",1)[0] for x in sources)==
          {"2013_05_28_drive_0009_sync/train":54,"2013_05_28_drive_0010_sync/train":46}, "new sources")
    check(len(new)==16 and len({tuple(x["block"]) for x in new})==14, "new pairs")
    check(Counter(x["id"].split("-")[0] for x in new)=={"0009":12,"0010":4}, "new triggers")
    check(sum(x["unet"] for x in new)==4 and not any(x["unet_pass"] for x in new), "light repair")
    eligible = {x["id"] for x in new if x["passing_candidates"]}
    check(eligible=={"0009-2419","0010-701"} and sum(len(x["passing_candidates"]) for x in new)==8,
          "candidate pool")
    check(all(x["budget_pass"]==([5,9] if x["id"] in eligible else []) and
              x["diffusion_pass"]==(x["id"] in eligible) for x in new), "budget replay")
    a = sum(i["diffusion_pass"] for i in new)
    b = sum(i["unet_pass"] or i["diffusion_pass"] for i in new)
    calls = 9*len(new)
    add("PrITTI · 新批严检", "100 窗触发 16 例，严格通过 · 额外调用", f"扩散 {a}/16 · {calls} 次", f"轻量优先 {b}/16 · {calls-9*sum(i['unet_pass'] for i in new)} 次")
    group = evidence["rollouts"]
    check_rollouts(group)
    check(len(evidence["rollouts-long"])==4, "long rollout count")
    for metric, key, target in (("生成满五步","steps",5),("平面连到 224 m","plane_x",224),("限高差后到 224 m","height_x",224)):
        scores = [sum(v[m][key]==target for v in group.values()) for m in MODES]
        check(len(set(scores[1:]))==1, "report each gated strategy separately")
        add(f"PrITTI · {metric}", "40 起点，含复跑共 64 组", f"原始 {scores[0]}/64", f"三种验收策略各 {scores[1]}/64")
    h = evidence["hero2964"]
    add("PrITTI · 2964 个案", "最远 X，平面 · 限高差", *[
        f'{name} {h[k]["plane_x"]:g} m · {h[k]["height_x"]:g} m' for name,k in (("原始","direct"),("组合","feedback"))])
    return rows


def reader_hash():
    files = [OUT/"README.md", OUT/"protocols.md", OUT/"pritti-audit.json", OUT/"reader.css", Path(__file__)]
    return hashlib.sha256("\n".join(f.read_text(encoding="utf-8") for f in files).encode()).hexdigest()


def build_reader(evidence):
    """Render the two editable Markdown sources as one offline, printable reading copy."""
    import markdown
    def render(name):
        source = (OUT/name).read_text(encoding="utf-8")
        body = markdown.markdown(source, extensions=["tables","fenced_code"])
        return (body.replace('href="protocols.md"', 'href="#evidence"')
                    .replace('href="README.md"', 'href="#report"')
                    .replace("<table>", '<div class="scroll"><table>')
                    .replace("</table>", "</table></div>"))

    report = render("README.md")
    chart = ['<figure><figcaption>2964 展示案例 · 从原街区起点可达的最远 X</figcaption>']
    for axis, label in (("plane_x","平面连通"), ("height_x","相邻高差 ≤ 0.35 m")):
        chart.append(f'<p>{label}</p>')
        for key,title in (("direct","原始外扩"),("feedback","组合方案")):
            x = evidence["hero2964"][key][axis]
            chart.append(f'<div class="line {key}">{title}<div class="axis"><div style="width:{x/224:.4%}"></div></div><b>{x:g} m</b></div>')
    chart.append('<small>比例尺为 X = 0–224 m。两种方案均生成满五步。</small></figure>')
    marker = "<p><strong>2964 展示个案"
    check(marker in report, "2964 figure position")
    report = report.replace(marker, "".join(chart) + marker)
    for i, anchor in [(2,"metrics"),(4,"screens"),(5,"reach")]:
        report = report.replace(f"<h2>{i}　", f'<h2 id="{anchor}">{i}　')
    return f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="source-sha256" content="{reader_hash()}">
<title>四方法实验总报告 | 三维语义城市场景生成</title>
<style>{(OUT/"reader.css").read_text(encoding="utf-8")}</style></head><body>
<nav><a href="../index.html#validation">项目主页</a><a href="#report">总报告</a>
<a href="#metrics">主表</a><a href="#screens">两批筛查</a><a href="#reach">224 m</a>
<a href="#evidence">配置与证据</a></nav>
<main><article id="report">{report}</article>
<article id="evidence">{render("protocols.md")}</article></main>
</body></html>
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh-pritti", action="store_true", help="requires local outputs, numpy and scipy")
    parser.add_argument("--write", action="store_true", help="update the Markdown and HTML tables")
    args = parser.parse_args()
    snapshot = OUT/"pritti-audit.json"
    evidence = local_evidence() if args.refresh_pritti else read(snapshot)
    rows = report_rows(evidence)
    body = "\n".join("                <tr>"+"".join(
        f'<td class="num">{html.escape(x)}</td>' if i>=2 else f"<td>{html.escape(x)}</td>"
        for i,x in enumerate(row))+"</tr>" for row in rows)
    md = ("\n| 方法与问题 | 样本与指标 | 基线或条件一 | 对照或条件二 |\n|---|---|---|---|\n"
          + "\n".join("| " + " | ".join(row) + " |" for row in rows) + "\n")
    if args.refresh_pritti:
        check(args.write or evidence==read(snapshot), snapshot)
        if args.write:
            snapshot.write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    targets = [(OUT/"README.md",md)]
    homepage = DOC/"index.html"
    if "<!-- results:start -->" in homepage.read_text(encoding="utf-8"):
        targets.append((homepage,body))
    for path, text in targets:
        old = path.read_text(encoding="utf-8")
        start,end = "<!-- results:start -->","<!-- results:end -->"
        prefix, rest = old.split(start)
        _, suffix = rest.split(end)
        new = prefix + start + "\n" + text + "\n" + end + suffix
        if args.write:
            path.write_text(new,encoding="utf-8")
        else:
            check(old==new, path)
    reader = OUT / "index.html"
    if args.write and reader.exists():
        reader.write_text(build_reader(evidence), encoding="utf-8")
    elif reader.exists():
        check(reader_hash() in reader.read_text(encoding="utf-8"), "regenerate the reader with --write")
    print(f"OK: {len(rows)} result rows; PrITTI {'local grids' if args.refresh_pritti else 'portable snapshot'}")


if __name__=="__main__":
    main()
