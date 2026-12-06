#!/usr/bin/env python3
"""Fail closed on missing, malformed, or non-finite triplane caches."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from common import write_json


def main() -> int:
    parser=argparse.ArgumentParser(); parser.add_argument("--data-root",type=Path,required=True)
    parser.add_argument("--report",type=Path,required=True); args=parser.parse_args()
    files=sorted(p for seq in [*range(8),9,10,8] for p in (args.data_root/f"{seq:02d}"/"triplane").glob("*.npy")
                 if seq != 8 or int(p.stem)%5 == 0)
    errors=[]; shapes={}; minima=[]; maxima=[]
    for path in files:
        try:
            value=np.load(path,mmap_mode="r"); shapes[str(tuple(value.shape))]=shapes.get(str(tuple(value.shape)),0)+1
            if value.shape != (16,160,160): errors.append(f"{path}: shape {value.shape}")
            elif not np.isfinite(value).all(): errors.append(f"{path}: non-finite")
            else: minima.append(float(value.min())); maxima.append(float(value.max()))
        except Exception as exc: errors.append(f"{path}: {exc}")
    if len(files)!=19945: errors.append(f"expected 19945 files, found {len(files)}")
    write_json(args.report,{"file_count":len(files),"shapes":shapes,"minimum":min(minima) if minima else None,
        "maximum":max(maxima) if maxima else None,"errors":errors,"valid":not errors})
    if errors:
        print("\n".join(errors[:20])); return 1
    print(f"OK: {len(files)} triplanes"); return 0
if __name__=="__main__": raise SystemExit(main())
