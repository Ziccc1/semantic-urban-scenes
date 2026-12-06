#!/usr/bin/env python3
"""Export real SemCity outputs to platform manifest v1 without altering native data."""
from __future__ import annotations
import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import yaml
from common import GRID_SHAPE,ROOT,sha256,write_json


def semantics():
    cfg=yaml.safe_load((ROOT/"dataset/semantic-kitti.yaml").read_text())
    max_raw=max(cfg["learning_map"]); lut=np.full(max_raw+1,255,dtype=np.uint16)
    for raw,learn in cfg["learning_map"].items(): lut[raw]=learn
    labels=[{"id":0,"name":"empty","color":"#FFFFFF","role":"empty"}]
    for learn in range(1,20):
        raw=cfg["learning_map_inv"][learn]; b,g,r=cfg["color_map"][raw]
        labels.append({"id":learn,"name":cfg["labels"][raw],"color":f"#{r:02X}{g:02X}{b:02X}","role":"semantic"})
    return lut,labels


def export_state(native:Path,package:Path,state_id:str,role:str,lut,max_points:int):
    raw=np.fromfile(native,dtype=np.uint16)
    if raw.size!=np.prod(GRID_SHAPE) or raw.max()>=len(lut): raise ValueError(f"invalid label volume: {native}")
    volume=lut[raw].reshape(GRID_SHAPE); xyz=np.argwhere((volume>0)&(volume<20)); labels=volume[tuple(xyz.T)]
    downsampled=False
    if max_points and len(xyz)>max_points:
        choose=np.linspace(0,len(xyz)-1,max_points,dtype=np.int64); xyz=xyz[choose]; labels=labels[choose]; downsampled=True
    centers=np.array([0.,-25.6,-2.])+(.5+xyz)*.2
    points=[[round(float(x),3),round(float(y),3),round(float(z),3),int(label)] for (x,y,z),label in zip(centers,labels)]
    native_rel=Path("source")/f"{state_id}.label"; display_rel=Path("display")/f"{state_id}.json"
    (package/native_rel).parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(native,package/native_rel)
    write_json(package/display_rel,{"voxel_size_xyz":[.2,.2,.2],"points":points,"source_point_count":int(np.count_nonzero((volume>0)&(volume<20))),
        "exported_point_count":len(points),"display_downsampled":downsampled})
    return {"id":state_id,"role":role,"format":"voxel_points_json","path":display_rel.as_posix(),
        "native_path":native_rel.as_posix(),"native_dtype":"uint16","native_shape_xyz":list(GRID_SHAPE),
        "native_axis_order":["x","y","z"],"native_sha256":sha256(package/native_rel)}


def main() -> int:
    parser=argparse.ArgumentParser(); parser.add_argument("--task",choices=["generation","inpainting"],required=True)
    parser.add_argument("--output",type=Path,required=True); parser.add_argument("--sample-id",required=True)
    parser.add_argument("--checkpoint-name",required=True); parser.add_argument("--checkpoint-sha256",required=True)
    parser.add_argument("--ae-checkpoint-name",required=True); parser.add_argument("--ae-checkpoint-sha256",required=True)
    parser.add_argument("--inference-log",type=Path,
        help="original generation/inpainting run JSON to retain as source/run.json")
    parser.add_argument("--native",type=Path,nargs="+",required=True,
        help="generation: outputs; inpainting: condition followed by seed-0..4 outputs")
    parser.add_argument("--max-display-points",type=int,default=120000,
        help="deterministic display-only thinning; native full-resolution labels are always retained")
    args=parser.parse_args(); expected=1 if args.task=="generation" else 6
    if len(args.native)!=expected: parser.error(f"{args.task} needs {expected} native paths")
    if args.output.exists() and any(args.output.iterdir()): raise RuntimeError("output package must be empty")
    args.output.mkdir(parents=True,exist_ok=True); lut,labels=semantics(); states=[]
    if args.task=="generation":
        for index,path in enumerate(args.native): states.append(export_state(path,args.output,f"seed-{index:04d}","output",lut,args.max_display_points))
    else:
        states.append(export_state(args.native[0],args.output,"condition","condition",lut,args.max_display_points))
        for seed,path in enumerate(args.native[1:]): states.append(export_state(path,args.output,f"output-seed-{seed:04d}","output",lut,args.max_display_points))
    source=args.output/"source"; source.mkdir(exist_ok=True)
    shutil.copyfile(ROOT/"repro/configs/semkitti-paper.json",source/"semkitti-paper.json")
    if args.inference_log:
        shutil.copyfile(args.inference_log,source/"run.json")
    else:
        write_json(source/"run.json",{"task":args.task,"sample_id":args.sample_id,
            "warning":"original inference log was not supplied to the exporter",
            "diffusion_checkpoint":{"name":args.checkpoint_name,"sha256":args.checkpoint_sha256},
            "autoencoder_checkpoint":{"name":args.ae_checkpoint_name,"sha256":args.ae_checkpoint_sha256}})
    write_json(source/"export.json",{"exported_at_utc":datetime.now(timezone.utc).isoformat(),
        "exporter":"repro/scripts/export_platform.py","max_display_points":args.max_display_points,
        "display_only_thinning":True,"native_files_retained_in_full":True})
    regions=[]
    if args.task=="inpainting":
        regions=[{"id":"inpaint-mask","state_id":"condition","role":"mask","min_xyz":[18.4,-4.2,-2.0],
                  "max_xyz":[25.4,-0.4,4.4],"native_bounds_half_open_xyz":[[92,127],[107,126],[0,32]]}]
    manifest={"schema_version":"1.0","method":"semcity","sample_id":args.sample_id,"task":args.task,
        "provenance":{"dataset":"SemanticKITTI","code_version":"5d317202a662df312a8db8f919ae436e5573e03b",
            "weights":{"name":args.checkpoint_name,"sha256":args.checkpoint_sha256},
            "autoencoder":{"name":args.ae_checkpoint_name,"sha256":args.ae_checkpoint_sha256},
            "config_path":"source/semkitti-paper.json","log_path":"source/run.json"},
        "coordinates":{"unit":"m","handedness":"right","up":"+Z","grid_min_xyz":[0,-25.6,-2],
            "extent_xyz":[51.2,51.2,6.4],"conversion":"center = grid_min + (index_xyz + 0.5) * 0.2"},
        "labels":labels,"states":states,"regions":regions}
    write_json(args.output/"manifest.json",manifest); print(args.output/"manifest.json"); return 0
if __name__=="__main__": raise SystemExit(main())
