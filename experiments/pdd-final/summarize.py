"""Recompute the archived five-window macro Road IoU without native data."""
import csv
from pathlib import Path
from statistics import mean


def main():
    p=Path(__file__).resolve().parent/'results/per_window_metrics.csv'
    with p.open(encoding='utf-8-sig',newline='') as f:
        rows=[r for r in csv.DictReader(f) if r['region']=='all']
    for k in ('F00','F10','F01','F11','V3-reference'):
        subset={r['case']:float(r['road_iou']) for r in rows if r['variant']==k}
        if len(subset)!=5:raise ValueError(f'{k} requires five formal window values')
        print(f'{k:>12}  {mean(subset.values()):.10f}  n={len(subset)}')


if __name__=='__main__':main()
