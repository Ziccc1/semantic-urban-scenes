"""Build an offline candidate workbench from a completed D/E comparison."""
import argparse
import csv
from html import escape
import json
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.collections import PolyCollection
from render_abc import projected_faces


def preview(folder):
    with np.load(folder / "evidence.npz") as data:
        old = np.isfinite(data["previous"][4, :8])
        new = np.isfinite(data["candidate"][4, 96:128])
        keep = data["keep_mask"]
    pixels = np.where(np.vstack((new, old))[:, :, None], [56, 123, 160], [230, 237, 242])
    pixels[31, old[0] & ~new[-1]] = [211, 67, 47]
    if keep.size:
        editable = ~keep[0, 0].astype(bool)
        editable = editable.repeat(8, axis=0).repeat(8, axis=1)[96:128]
        pixels[:32][editable] = (pixels[:32][editable] + [251, 177, 51]) // 2
    Image.fromarray(pixels.astype(np.uint8)).resize((768, 160), Image.Resampling.NEAREST).save(folder / "road.png")


def render_layout(folder, step):
    camera = np.array([.43, -.42, .8])
    camera /= np.linalg.norm(camera)
    right = np.cross([0, 0, 1], camera)
    right /= np.linalg.norm(right)
    projection = np.column_stack((right, np.cross(camera, right)))
    tri, colors = projected_faces(folder / "layout.npy", camera, projection)
    frame = np.array([[x, y, z] for x in (0, 64 + 32 * step)
                      for y in (-32, 32) for z in (-6, 20)]) @ projection
    fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
    ax.add_collection(PolyCollection(tri, facecolors=colors, edgecolors="none", antialiased=False))
    ax.set(xlim=(frame[:, 0].min() - 3, frame[:, 0].max() + 3),
           ylim=(frame[:, 1].min() - 3, frame[:, 1].max() + 3))
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(folder / "scene.png", dpi=105)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    root = args.run
    records = []
    sections, rows = [], []
    for policy in ("D", "E"):
        for step in (1, 2):
            parent = root / policy / f"visualizations/seed_0/scene_0_step_{step}"
            record = json.loads((parent / "record.json").read_text(encoding="utf-8"))
            records.append(record)
            cards = []
            candidates = [{"id": "first", "seam": record["first"],
                           "seed": record["first_seed"], "retention": {}, "gates": {}},
                          *record["candidates"]]
            for item in candidates:
                folder = parent / "candidates" / item["id"]
                preview(folder)
                render_layout(folder, step)
                url = folder.relative_to(root).as_posix()
                seam = item["seam"]
                change = item["retention"].get("protected_class_change_rate")
                rate = "—" if change is None else f"{change:.2%}"
                height = seam["road_height_p95_m"]
                height_text = "—" if height is None else f"{height:.3f} m"
                selected = item["id"] == record["selected"]
                failed = "、".join(key for key, passed in item["gates"].items() if not passed)
                rows.append({
                    "policy": policy, "step": step, "id": item["id"], "seed": item["seed"],
                    "selected": selected, **seam, **item["retention"],
                    "seconds": item.get("seconds"), "failed_gates": failed,
                    "missing_only_choice": item.get("missing_only_choice"),
                    "constrained_choice": item.get("constrained_choice"),
                })
                cards.append(f'''<details {"open" if selected else ""}><summary>
{escape(item["id"])} {" · 已采用" if selected else ""} · 缺失 {seam["missing_columns"]} 列
 · 高差 P95 {height_text} · 保留区类别变化 {rate}</summary>
<p>种子 {item["seed"]} · 未通过的约束 {escape(failed or "—")}</p>
<div class="views"><img src="{url}/road.png" alt="道路与局部修复掩码">
<img src="{url}/scene.png" alt="候选三维布局"></div>
<a href="{url}/evidence.npz">栅格与掩码</a> · <a href="{url}/layout.npy">三维布局</a></details>''')
            sections.append(f"<section><h2>{policy} · 第 {step} 步</h2>"
                            f"<p>{record['calls']} 次生成 · 采用 {escape(record['selected'])}</p>"
                            + "".join(cards) + "</section>")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (root / "candidates.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (root / "summary.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    (root / "index.html").write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PrITTI 候选修复工作台</title>
<style>body{margin:auto;max-width:1100px;padding:28px 18px;font:16px/1.6 system-ui;background:#f4f6fa;color:#152b3d}
section,details{padding:12px;border:1px solid #dbe3eb;border-radius:8px;background:white;margin:10px 0}
summary{cursor:pointer}.views{display:grid;grid-template-columns:1fr 1fr;gap:12px;align-items:center}
img{width:100%}@media(max-width:650px){.views{grid-template-columns:1fr}}</style>
<h1>PrITTI 候选修复工作台</h1><p>D 按缺路列数选择，E 同时检查接缝高差和保留区。
蓝色是道路，橙色叠层是放开的修复范围，红色标出缺失列。物体指标按类别统计数量变化。</p>
<a href="candidates.csv">下载候选指标</a> · <a href="summary.json">查看采用记录</a>'''
                             + "".join(sections), encoding="utf-8")
    print(root / "index.html")


if __name__ == "__main__":
    main()
