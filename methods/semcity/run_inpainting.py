#!/usr/bin/env python3
from __future__ import annotations
import argparse,hashlib,json,os,random,runpy,subprocess,sys,time
from pathlib import Path
from unittest.mock import patch
import numpy as np,torch

LOCK="5d317202a662df312a8db8f919ae436e5573e03b"; SHAPE=(256,256,32)
def main():
    p=argparse.ArgumentParser(); p.add_argument("--upstream",type=Path,required=True); p.add_argument("--input",type=Path,required=True); p.add_argument("--output",type=Path,required=True); p.add_argument("--seeds",nargs="+",type=int,default=[0,1,2,3,4]); a=p.parse_args()
    if a.seeds!=[0,1,2,3,4]: raise RuntimeError("formal inpainting requires seeds 0 1 2 3 4")
    head=subprocess.run(["git","rev-parse","HEAD"],cwd=a.upstream,capture_output=True,text=True,check=True).stdout.strip()
    if head!=LOCK: raise RuntimeError(f"wrong upstream commit: {head}")
    for key in ("SEMCITY_SEMKITTI_ROOT","SEMCITY_AE_CHECKPOINT","SEMCITY_DIFF_CHECKPOINT"):
        if not os.environ.get(key): raise RuntimeError(f"{key} is required")
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    condition=np.fromfile(a.input,dtype=np.uint16)
    if condition.size!=np.prod(SHAPE): raise RuntimeError("condition shape mismatch")
    condition=condition.reshape(SHAPE); mask=np.zeros(SHAPE,bool); mask[92:127,107:126,:]=True; a.output.mkdir(parents=True,exist_ok=True); np.save(a.output/"mask.npy",mask)
    records=[]
    for seed in a.seeds:
        folder=a.output/f"seed-{seed:04d}"; folder.mkdir(exist_ok=True); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        old=(Path.cwd(),sys.argv[:],sys.path[:]); started=time.time()
        try:
            os.chdir(a.upstream); sys.path.insert(0,str(a.upstream)); sys.argv=["inpainting.py","--dataset","kitti","--batch_size","1","--mlp_hidden_channels","128","--steps","100","--save_path",str(folder),"--load_path",str(a.input),"--gpu_id","0"]
            with patch("builtins.input",side_effect=["107 126 92 127","n","n"]): runpy.run_path(str(a.upstream/"sampling/inpainting.py"),run_name="__main__")
        finally: os.chdir(old[0]); sys.argv=old[1]; sys.path[:]=old[2]
        target=folder/"inpainting.label"; result=np.fromfile(target,dtype=np.uint16).reshape(SHAPE); outside=int(np.count_nonzero((result!=condition)&~mask)); inside=int(np.count_nonzero((result!=condition)&mask))
        if outside: raise RuntimeError(f"seed {seed}: {outside} voxels changed outside mask")
        if not inside: raise RuntimeError(f"seed {seed}: no voxel changed inside mask")
        records.append({"seed":seed,"output":str(target.relative_to(a.output)),"sha256":hashlib.sha256(target.read_bytes()).hexdigest(),"inside_changed_voxels":inside,"outside_changed_voxels":outside,"elapsed_seconds":time.time()-started})
    if len({record["sha256"] for record in records})!=len(records): raise RuntimeError("duplicate inpainting outputs across seeds")
    (a.output/"run.json").write_text(json.dumps({"upstream_commit":head,"condition":str(a.input),"mask_half_open_xyz":[[92,127],[107,126],[0,32]],"repaint":{"jump_size":20,"resamplings":5},"outputs":records},indent=2)+"\n")
if __name__=="__main__": main()
