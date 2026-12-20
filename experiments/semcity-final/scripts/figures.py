"""Presentation figures from SC-5 labels and SC-6 tables, never scoring images."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Rectangle
import numpy as np

from diagnostics import HERE, CASES, evaluate, csv_rows, region

OUT = HERE / "figures"
INK, MUTED, POS, NEG, LINE = "#152d40", "#52677a", "#007b73", "#ba462c", "#dce3e9"
BLUE, GOLD = "#0366bd", "#df6803"


def label(fig, x, y, txt, size, color=INK, weight="normal", **kw):
    fig.text(x, y, txt, fontsize=size, color=color, weight=weight, va="center", **kw)


def precision():
    data = json.loads((HERE / 'results/precision-audit.json').read_text())
    fig = plt.figure(figsize=(14, 7.5))
    label(fig, .05, .925, '生成图不变，换成连续参考帧后，Precision 大幅下降', 24, weight='bold')
    label(fig, .05, .847, 'SemanticKITTI  08    /    事后交叉复核    /    每组上下两行使用完全相同的生成图，只替换真实参考集', 13, MUTED)
    label(fig, .05, .747, '生成样本', 14, weight='bold')
    label(fig, .202, .747, '真实参考', 14, weight='bold')
    label(fig, .377, .747, '落在真实样本特征邻域内的生成图比例', 14, weight='bold')
    label(fig, .935, .747, '命中数 / 总数', 14, ha='right', weight='bold')
    for j, n in enumerate((815, 4071)):
        cy = .588 - j*.235
        label(fig, .05, cy, f'{n:,} 张', 17, weight='bold')
        for i, (m, color, legend) in enumerate(((815, POS, '每 5 帧取 1 帧'), (4071, NEG, '连续 4,071 帧'))):
            row = next(r for r in data['comparisons'] if r['generated'] == n and r['real'] == m)
            y = cy + .046 - .092*i
            label(fig, .202, y, legend, 13, color)
            w = row['precision'] * 1.24
            fig.add_artist(Rectangle((.377, y-.019), w, .038, transform=fig.transFigure, color=color, lw=0))
            label(fig, .387+w, y, f"{row['precision']:.2%}", 14, color, weight='bold')
            label(fig, .935, y, f"{row['precision_hits']:,} / {n:,}", 14, ha='right')
    a, b = data['references']
    label(fig, .05, .171, f"参考集第三近邻距离中位数从 {a['median_radius']:.2f} 降至 {b['median_radius']:.2f}。全量参考中，{b['neighbors_within_3_frames']/b['total_neighbors']:.1%} 的前三近邻与中心帧只相隔 1–3 帧。", 14, weight='bold')
    label(fig, .05, .079, '距离来自 VGG16 特征。参考数量和帧间隔同时变化，不能只归因于其中一个。非等量组合仅用于诊断，不替换正式分数。', 12, MUTED)
    fig.savefig(OUT / 'sc6-precision.png', dpi=175)
    plt.close(fig)


def effect():
    levels = json.loads((HERE / "results/sc5.json").read_text())["levels"]
    data = csv_rows("results/per-window.csv")
    diag = json.loads((HERE / "results/sc5-disagreement.json").read_text())
    fig = plt.figure(figsize=(14, 7.5))
    label(fig, .04, .928, "先编辑相邻区域，目标区的恢复也会变化", 25, weight="bold")
    label(fig, .04, .855, "SemanticKITTI  08    /    固定 24 窗 × 4 档重叠 × 3 对种子    /    同一窗口、同一目标区 B、同一 B 种子", 13, MUTED)
    label(fig, .04, .76, "目标区 mIoU 变化（百分点）", 16, weight="bold")
    label(fig, .637, .76, "两条路径的输出有多少不同？", 16, weight="bold")
    ax = fig.add_axes([.092, .24, .475, .44])
    ax.axvline(0, color=INK, lw=1.2)
    for j, rec in enumerate(levels):
        pct = rec["overlap_pct"]
        v = sorted(float(w["delta_pp"]) for w in data if int(w["overlap_pct"]) == pct)
        ax.scatter(v, j + np.linspace(-.17, .17, len(v)), s=21, color="#9cadbc", alpha=.8, lw=0)
        ax.plot(rec["delta_pp_ci95"], [j]*2, lw=4, color=NEG, solid_capstyle="round")
        ax.scatter(rec["delta_pp"], j, c=NEG, s=90, edgecolors="white", zorder=4)
        ax.text(12.8, j, f"{rec['delta_pp']:+.2f}", color=NEG, va="center", ha="right", fontsize=14, weight="bold")
    ax.set(xlim=(-25, 13), ylim=(3.5, -.5), yticks=range(4),
           yticklabels=[f"{r['overlap_pct']}%" for r in levels], xticks=[-20, -15, -10, -5, 0, 5, 10])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=MUTED, labelsize=12, pad=7)
    for j in range(4):
        ax.axhline(j+.5, color=LINE, lw=.8, zorder=-1)
    label(fig, .092, .143, "灰点：逐窗均值     红点及线：总体均值与空间块重采样 95% 区间", 11, MUTED)
    ax = fig.add_axes([.67, .24, .287, .44])
    for j, r in enumerate(diag):
        for shift, field, color in [(-.14, "mean_rate", POS), (.14, "mean_far_rate", BLUE)]:
            x = 100*r[field]
            ax.barh(j+shift, x, .205, color=color)
            ax.text(x+.055, j+shift, f"{x:.2f}%", va="center", fontsize=12, color=color)
    ax.set(xlim=(0, 3.3), ylim=(3.5, -.5), yticks=range(4),
           yticklabels=[f"{r['overlap_pct']}%" for r in levels], xticks=[])
    ax.tick_params(length=0, labelsize=12, colors=MUTED)
    ax.spines[:].set_visible(False)
    label(fig, .67, .167, "■  B 内全部有效体素", 11, POS)
    label(fig, .67, .122, "■  B 远端固定 8 格（所有档均不与 A 相交）", 11, BLUE)
    label(fig, .04, .05, "横向对照：先 A 后 B 减直接 B。右图是两次预测学习标签不同的比例，按窗等权，不是错误率。纵轴均为 A 与 B 的几何重叠率。", 11, MUTED)
    fig.savefig(OUT / "sc5-effect.png", dpi=175)
    plt.close(fig)

def cases(examples, cfg):
    palette = np.array([cfg["color_map"][cfg["learning_map_inv"][k]][::-1] for k in range(20)], dtype=np.uint8)
    palette[0] = [233, 239, 242]
    fig = plt.figure(figsize=(15, 8.2))
    label(fig, .035, .931, "同一目标区，两条编辑路径", 25, weight="bold")
    label(fig, .035, .862, "重叠 50%    /    种子 A = 0，B = 100    /    俯视图显示每列最高有效非空类别，差异图统计全部高度", 13, MUTED)
    for j, name in enumerate(["原场景与掩码", "第一步 A", "直接编辑 B", "先 A 后 B", "B 内两输出差异"]):
        label(fig, .224+j*.166, .781, name, 14, ha="center", weight="bold")
    for i, sid in enumerate(CASES):
        r, t, valid, volumes = examples[sid]
        cy = .644 - .214*i
        label(fig, .035, cy+.048, sid.replace("-", "/"), 14, weight="bold")
        label(fig, .035, cy, ["道路", "混合", "建筑"][i], 13, MUTED)
        delta = float(r["delta_pp"])
        label(fig, .035, cy-.046, f"{delta:+.2f} pp", 14, POS if delta > 0 else NEG, weight="bold")
        xmin = min(t["a"][0][0], t["b"][0][0])-4
        ymin = t["b"][1][0]-6
        crop = np.s_[xmin:xmin+56, ymin:ymin+32, :]
        diff = ((volumes[2] != volumes[3]) & valid & region(t["b"]))[crop].sum(axis=2)
        for j in range(5):
            ax = fig.add_axes([.146+.166*j, cy-.078, .156, .16])
            if j == 4:
                ax.imshow(diff.T, origin="lower", interpolation="nearest",
                          cmap=ListedColormap(["#e9eff2", "#f3ba58", "#ed7030", "#a62629"]),
                          norm=BoundaryNorm([0, 1, 2, 5, 33], 4))
                note = f"{diff.sum():,} / {int(r['valid_b']):,} 个体素"
            else:
                v = np.where(valid[crop], volumes[j][crop], 0)
                top = 31 - np.argmax(v[:, :, ::-1] != 0, axis=2)
                bev = np.take_along_axis(v, top[..., None], axis=2)[..., 0]
                ax.imshow(palette[bev.T], origin="lower", interpolation="nearest")
                note = ["", "", f"B mIoU  {float(r['direct_miou']):.2%}",
                        f"B mIoU  {float(r['sequential_miou']):.2%}"][j]
            for key, color, style in [("b", BLUE, "-"), ("a", GOLD, "--")]:
                if key == "a" and j > 1:
                    continue
                box = t[key]
                ax.add_patch(Rectangle((box[0][0]-xmin-.5, box[1][0]-ymin-.5), 32, 20,
                                       fill=False, lw=1.9, linestyle=style, ec=color))
            ax.set_axis_off()
            label(fig, .224+j*.166, cy-.096, note, 10.5, MUTED, ha="center")
    label(fig, .035, .057, "橙色虚线：前序编辑区 A", 11, GOLD)
    label(fig, .242, .057, "蓝色实线：固定目标区 B", 11, BLUE)
    label(fig, .445, .057, "差异图每列：灰 0、黄 1、橙 2–4、红 ≥5 个不同体素。左侧为单对种子的百分点差值。", 11, MUTED)
    fig.savefig(OUT / "sc5-cases.png", dpi=175)
    plt.close(fig)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workspace", required=True, type=Path)
    p.add_argument("--font", default="Noto Sans CJK JP")
    args = p.parse_args()
    plt.rcParams.update({"font.family": args.font, "axes.unicode_minus": False})
    OUT.mkdir(exist_ok=True)
    precision()
    effect()
    _, examples, cfg = evaluate(args.workspace.resolve())
    cases(examples, cfg)
