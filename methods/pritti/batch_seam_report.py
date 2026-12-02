"""Recompute +X step-one seam diagnostics from cached road rasters."""

import argparse
from collections import Counter
import csv
from html import escape
import json
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image


def analyze(batch, index, target, report_dir):
    folder = batch / f"scene_{index}_step_1"
    record = json.loads((folder / "record.json").read_text(encoding="utf-8"))
    if record["sample"] != target or record["strategy"] != "A" or record["step"] != 1:
        raise ValueError(f"Record does not match screening manifest: {folder}")
    with np.load(folder / "road.npz") as data:
        old, new = data["previous"], data["adopted"]
    if old.shape != (256, 256) or new.shape != old.shape:
        raise ValueError(f"Unexpected raster shape in {folder}")
    before, after = old[0], new[127]
    expected, actual = np.isfinite(before), np.isfinite(after)
    both = expected & actual
    missing = np.flatnonzero(expected & ~actual)
    runs = [run for run in np.split(missing, np.flatnonzero(np.diff(missing) > 1) + 1) if run.size]
    longest = max((run.size for run in runs), default=0)
    if (int(both.sum()), missing.size) != (
        record["final"]["crossing_columns"], record["final"]["missing_columns"]
    ):
        raise ValueError(f"Cached raster and recorded counts disagree: {folder}")
    status = ("无原侧道路" if not expected.any() else "触发复核" if longest >= 4
              else "短缺失" if longest else "无缺失")
    sample = "/".join(PurePosixPath(target).parts[-3:])
    image_name = f"{batch.parents[1].name}-{index:02d}.png"
    strip = np.vstack((np.isfinite(new[120:128]), np.isfinite(old[:8])))
    pixels = np.empty((17, 256, 3), dtype=np.uint8)
    pixels[:8] = np.where(strip[:8, :, None], [58, 132, 173], [229, 236, 241])
    pixels[8] = [35, 54, 74]
    pixels[8, missing] = [215, 83, 52]
    pixels[9:] = np.where(strip[8:, :, None], [58, 132, 173], [229, 236, 241])
    Image.fromarray(pixels).resize((1024, 102), Image.Resampling.NEAREST).save(report_dir / "evidence" / image_name)
    return {
        "sample": sample, "batch": batch.parents[1].name, "status": status,
        "original_road_columns": int(expected.sum()), "paired_road_columns": int(both.sum()),
        "missing_columns": int(missing.size), "longest_missing_m": longest * 0.25,
        "road_height_p95_m": round(float(np.percentile(np.abs(after[both] - before[both]), 95)), 4) if both.any() else None,
        "missing_intervals_y_m": ", ".join(f"[{-32 + run[0]*.25:.2f}, {-32 + (run[-1]+1)*.25:.2f})" for run in runs),
        "image": f"evidence/{image_name}", "source": str(folder),
    }


def write_report(rows, out):
    counts = Counter(row["status"] for row in rows)
    cards = "".join(f'<div><strong>{counts[status]}</strong>{status}</div>'
                    for status in ("触发复核", "短缺失", "无缺失", "无原侧道路"))
    entries = []
    for row in rows:
        height = row["road_height_p95_m"]
        entries.append(f'''<details data-status="{row["status"]}">
<summary><span class="sample">{escape(row["sample"])}</span><span>{row["status"]}</span>
<span>{row["longest_missing_m"]:.2f} m</span><span>{row["missing_columns"]} 列</span></summary>
<div class="body"><p>原侧道路 {row["original_road_columns"]} 列 · 两侧同为道路 {row["paired_road_columns"]} 列 · 道路高差 P95 {f"{height:.3f} m" if height is not None else "无可比列"}</p>
<img src="{row["image"]}" alt="接缝上下两侧道路栅格，橙色为新增侧缺失位置" loading="lazy">
<div class="axis"><span>Y = −32 m</span><span>Y = +32 m</span></div>
<p>缺失区间 Y（米） {row["missing_intervals_y_m"] or "无"}</p>
<small>{escape(row["source"])}</small></div></details>''')
    html = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PrITTI 批量接缝诊断</title>
<style>
*{{box-sizing:border-box}} body{{margin:0;background:#f4f6f8;color:#172d40;font:16px/1.55 system-ui,sans-serif}}
main{{max-width:1100px;margin:auto;padding:38px 20px}} h1{{font-size:clamp(27px,5vw,44px);margin:0}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(135px,1fr));gap:12px;margin:24px 0}}
.cards div,details{{background:white;border:1px solid #d9e2e9;border-radius:9px}}
.cards div{{padding:15px}} strong{{display:block;font-size:30px}} details{{margin:8px 0}}
summary{{cursor:pointer;padding:13px;display:grid;grid-template-columns:2.5fr 1fr .7fr .6fr;gap:8px}}
summary .sample{{overflow-wrap:anywhere;font-weight:650}} .body{{padding:0 14px 14px}}
img{{display:block;width:100%;image-rendering:pixelated}} .axis{{display:flex;justify-content:space-between}}
small{{overflow-wrap:anywhere}} select{{padding:6px;background:white;color:inherit}}
@media(max-width:600px){{summary{{grid-template-columns:1fr 1fr}} summary .sample{{grid-column:span 2}}}}
</style>
<main><h1>PrITTI 批量接缝诊断</h1>
<p>{len(rows)} 个验证街区 · +X 单步扩展 · 网格化前道路栅格</p>
<div class="cards">{cards}</div>
<p>每列宽 0.25 米。原侧有道路而新增侧同列缺路时计为缺失，连续至少 1 米触发人工复核。
上半带是新增侧，下半带是原侧。蓝色为道路，橙色为缺失列，横线为接缝。
相邻格高差包含自然坡度。筛查结果用于定位候选，依据它无法确认整条道路是否断开。</p>
<label>筛选 <select id="status"><option value="">全部</option>
{''.join(f"<option>{status}</option>" for status in ("触发复核", "短缺失", "无缺失", "无原侧道路"))}
</select></label> <a href="seam_batch.csv">下载 CSV</a>
<section aria-label="样例记录">{''.join(entries)}</section></main>
<script>document.getElementById("status").addEventListener("change", function () {{
document.querySelectorAll("details").forEach(row => {{row.hidden = !!this.value && row.dataset.status !== this.value;}});
}});</script></html>'''
    (out / "index.html").write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("abc", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    (args.out / "evidence").mkdir(parents=True, exist_ok=True)
    rows = []
    for manifest in sorted(args.abc.glob("screen*/visualizations/seed_0/target_paths_subset.csv")):
        with manifest.open(newline="", encoding="utf-8") as source:
            rows.extend(analyze(manifest.parent, i, row["target_path"], args.out)
                        for i, row in enumerate(csv.DictReader(source)))
    if not rows or len({row["sample"] for row in rows}) != len(rows):
        raise SystemExit("Expected one screening record per unique sample")
    rows.sort(key=lambda row: (row["status"] == "无原侧道路", -row["longest_missing_m"], row["sample"]))
    with (args.out / "seam_batch.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    write_report(rows, args.out)
    print(len(rows), dict(Counter(row["status"] for row in rows)), args.out / "index.html")


if __name__ == "__main__":
    main()
