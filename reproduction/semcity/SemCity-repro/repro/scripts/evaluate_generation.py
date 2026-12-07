#!/usr/bin/env python3
"""Compute the paper's torch-fidelity metric family on 815 paired render sets."""
from __future__ import annotations
import argparse
from pathlib import Path
import json
from common import write_json


def png_count(path): return len(list(path.glob("*.png")))
def main() -> int:
    parser=argparse.ArgumentParser(); parser.add_argument("--real",type=Path,required=True)
    parser.add_argument("--generated",type=Path,required=True); parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--cpu",action="store_true"); args=parser.parse_args()
    if png_count(args.real)!=815 or png_count(args.generated)!=815:
        raise RuntimeError(f"Expected 815 PNGs per set, got {png_count(args.real)}/{png_count(args.generated)}")
    protocols=[json.loads((folder/"render_protocol.json").read_text()) for folder in (args.real,args.generated)]
    if protocols[0] != protocols[1] or not protocols[0].get("formal_metrics_eligible"):
        raise RuntimeError("Real/generated render protocols differ or used diagnostic voxel thinning")
    import torch_fidelity
    # The formal suite contains 815 samples.  torch-fidelity defaults KID to
    # subsets of 1000 and therefore rejects this paper-sized evaluation set;
    # use every formal sample in each of the default 100 unbiased estimates.
    result=torch_fidelity.calculate_metrics(input1=str(args.generated),input2=str(args.real),cuda=not args.cpu,
        isc=True,fid=True,kid=True,prc=True,kid_subset_size=815,kid_subsets=100,verbose=True)
    serial={key:float(value) for key,value in result.items()}
    acceptance={"fid":serial.get("frechet_inception_distance",float("inf"))<=67.86,
        "kid":serial.get("kernel_inception_distance_mean",float("inf"))<=.048,
        "is":serial.get("inception_score_mean",0)>=2.60,
        "precision":serial.get("precision",0)>=.312,"recall":serial.get("recall",0)>=.256}
    write_json(args.output,{"metrics":serial,"paper_reference":{"fid":56.55,"kid":.04,"is":3.25,"precision":.39,"recall":.32},
        "acceptance":acceptance,"all_acceptance_passed":all(acceptance.values()),"sample_count":815,
        "protocol":{"library":"torch-fidelity","library_version":getattr(torch_fidelity,"__version__","unknown"),"kid_subset_size":815,"kid_subsets":100,
            "note":"All formal samples are used; torch-fidelity's default subset size 1000 is invalid for N=815."}})
    return 0 if all(acceptance.values()) else 2
if __name__=="__main__": raise SystemExit(main())
