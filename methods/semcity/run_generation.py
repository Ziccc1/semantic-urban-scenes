#!/usr/bin/env python3
from __future__ import annotations
import argparse,hashlib,json,os,random,runpy,subprocess,sys,time
from pathlib import Path
import numpy as np,torch

LOCK="5d317202a662df312a8db8f919ae436e5573e03b"
def main():
    p=argparse.ArgumentParser(); p.add_argument("--upstream",type=Path,required=True); p.add_argument("--output",type=Path,required=True); p.add_argument("--seed",type=int,required=True); a=p.parse_args()
    head=subprocess.run(["git","rev-parse","HEAD"],cwd=a.upstream,capture_output=True,text=True,check=True).stdout.strip()
    if head!=LOCK: raise RuntimeError(f"wrong upstream commit: {head}")
    for key in ("SEMCITY_SEMKITTI_ROOT","SEMCITY_AE_CHECKPOINT","SEMCITY_DIFF_CHECKPOINT"):
        if not os.environ.get(key): raise RuntimeError(f"{key} is required")
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    a.output.mkdir(parents=True,exist_ok=True); random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    old=(Path.cwd(),sys.argv[:],sys.path[:]); started=time.time()
    try:
        os.chdir(a.upstream); sys.path.insert(0,str(a.upstream)); sys.argv=["generation.py","--dataset","kitti","--num_samples","1","--batch_size","1","--mlp_hidden_channels","128","--steps","100","--save_path",str(a.output),"--gpu_id","0"]
        runpy.run_path(str(a.upstream/"sampling/generation.py"),run_name="__main__")
    finally: os.chdir(old[0]); sys.argv=old[1]; sys.path[:]=old[2]
    target=a.output/"sample/0.label"; digest=hashlib.sha256(target.read_bytes()).hexdigest()
    (a.output/"run.json").write_text(json.dumps({"seed":a.seed,"upstream_commit":head,"elapsed_seconds":time.time()-started,"output":"sample/0.label","sha256":digest},indent=2)+"\n")
if __name__=="__main__": main()
