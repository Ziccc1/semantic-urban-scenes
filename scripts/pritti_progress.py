"""Small read-only progress scan. Only the Markdown status file is replaced."""
from datetime import datetime
import json
import os
from pathlib import Path
import sys


def show(out, pilot):
    status = (out/"status").read_text().strip() if (out/"status").exists() else "prepared"
    labels = {"prepared": "清单已核验", "waiting_for_pilot": "生成试测进行中，后续任务已排队",
              "verifying_pilot": "核验生成缓存", "primary": "五步写回主实验", "repeats": "追加种子配对",
              "audit_primary": "复核主实验", "audit_repeats": "复核追加种子", "screen": "筛查新增窗口",
              "audit_screen": "汇总新增窗口", "complete": "队列已结束，请核查各项汇总", "interrupted": "已中断"}
    sampled = sum((p.parent / "objects_vector.gz").is_file()
                  for p in (pilot/"samples_cache").glob("*/*/ground_raster.gz"))
    done = list((out/"rollouts").glob("*/*/summary.json"))
    paired = [p for p in done if p.parent.name.startswith("feedback-")
              and (p.parent.parent/p.parent.name.replace("feedback-", "display_only-")/"summary.json").is_file()]
    primary = sum(p.parent.name.endswith("-0") for p in paired)
    windows = [json.loads(p.read_text()) for p in (out/"screen").glob("*/screen.json")]
    audit = pilot/"pilot-summary.json"
    note = "待核验 100 组缓存文件。"
    if audit.is_file():
        value = json.loads(audit.read_text())
        note = (f"已核验 100 组缓存，生成与保存用时 {value['seconds']:.1f} 秒，"
                f"每例 {value['seconds_per_saved_sample']:.2f} 秒，原始缓存 {value['bytes']/1e6:.2f} MB。"
                f"按本机本批速度线性估算，5 万例仅采样约 {value['seconds']*500/3600:.1f} 小时。")
    history = ""
    archives = [out/("historical-"+name+"-summary.json") for name in ("primary","repeats")]
    if all(p.exists() for p in archives):
        past = [json.loads(p.read_text()) for p in archives]
        matched = sum(x["display_only"]["n"] for x in past)
        valid = sum(x["first_write"]["observable_pairs"] for x in past)
        history = (f"### 历史数据复核（与新实验分列）\n\n"
                   f"旧记录仅比较两种修复分支。首步条件一致的有 23/40 组主实验、11/24 组追加种子。"
                   f"核对到首次写回或分支终止，最终满足同条件的共 {matched}/64 组。"
                   f"其中只有 {valid} 组发生写回且两侧都有下一步可观测结果，无法据此判断整体效果。"
                   f"明细见 `historical_preintervention.csv`。")
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    cloud = ""
    if (out/"cloud-check.json").exists():
        when, batches, saved, sec, free, valid = json.loads((out/"cloud-check.json").read_text())
        cloud = (f"### A800 云端生成 · 最近一次人工检查 {when}\n\n"
                 f"已保存 **{saved:,} / 50,000** 例（{saved/500:.2f}%），共 {batches} 批。"
                 f"最近 10 批平均 {sec:.2f} 秒/批，最新批次校验{'通过' if valid else '未通过'}。"
                 f"数据盘剩余 {free:.1f} GiB。云端记录仅在连接检查时更新，完成生成后仍需核验、下载和关机。\n")
    if (out/"cloud-final.md").exists():
        cloud = (out/"cloud-final.md").read_text(encoding="utf-8")
    content = f"""# PrITTI 实验进度

{cloud}
### 本机队列

**{labels.get(status, status)}**　更新时间 {now}

| 实验 | 已保存 | 计划 | 说明 |
|---|---:|---:|---|
| DiT-B 生成试测 | {sampled} | 100 | 仅统计栅格和图元文件均已保存的样本 |
| 写回主实验 | {primary} | 40 | 种子 0，两个分支均保存才算一对 |
| 写回追加种子 | {len(paired)-primary} | 24 | 12 个起点各加 73 和 314 两个种子 |
| 新增接缝筛查 | {len(windows)} | 437 | 另有原清单前 100 窗，不重复计数 |

{note}

已保存 {len(done)} 条五步实验分支，包含按规则早停的结果。新增筛查已触发 {sum(x["triggered"] for x in windows)} 窗，其中 {sum(len(x["candidates"]) == 9 for x in windows)} 窗已保存全部九个候选。

{history}

### 结果位置

- 试测目录为 `../{pilot.name}/`。生成参数为 250 步、引导系数 1.0、种子 0、每批 6 例。只计生成和缓存，未渲染、未计算 FID。
- `historical_pairs.csv` 为旧实验输入检查。本批 40 个主种子起点和 24 个追加种子组合的首步条件核查结果分开记录。新实验从相同父状态共享条件，发生写回后允许轨迹分化。
- `primary-summary.json` 与 `repeats-summary.json` 在各阶段完成并核验后写入。对同一修复目标的下一步保留率，查阅各阶段的 `-matched-retention.csv` 表，仅计双方均有后续观察的首次写回。到达 224 m 分为生成完成、平面连通、逐边高差不超过 0.35 m 三种判据。
- `screen-summary/summary.json` 和 `fixed-pool/summary.json` 只统计新增的 437 窗。触发后才进入九候选对照。
- 运行记录见 `timeline.log`、`primary.log`、`repeats.log`、`screen.log`。本机进度每分钟刷新，请核对更新时间。进度计数不代表通过验收。
"""
    tmp = out/f"progress-{os.getpid()}.tmp"
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(out/"progress.md")


if __name__ == "__main__":
    show(Path(sys.argv[1]), Path(sys.argv[2]))
