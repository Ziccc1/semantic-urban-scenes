#!/usr/bin/env python3
"""Export native SemCity labels as a platform manifest-v1 package."""
from __future__ import annotations
import argparse,hashlib,json,shutil
from datetime import datetime,timezone
from pathlib import Path
import numpy as np,yaml
SHAPE=(256,256,32); HERE=Path(__file__).resolve().parent
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value): path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n")
def mapping(path):
    cfg=yaml.safe_load(path.read_text()); lut=np.full(max(cfg["learning_map"])+1,255,dtype=np.uint16)
    for raw,learn in cfg["learning_map"].items(): lut[raw]=learn
    labels=[{"id":0,"name":"empty","color":"#FFFFFF","role":"empty"}]
    for learn in range(1,20):
        raw=cfg["learning_map_inv"][learn]; b,g,r=cfg["color_map"][raw]
        labels.append({"id":learn,"name":cfg["labels"][raw],"color":f"#{r:02X}{g:02X}{b:02X}","role":"semantic"})
    return lut,labels
def state(native,root,identifier,role,lut,limit):
    raw=np.fromfile(native,dtype=np.uint16)
    if raw.size!=np.prod(SHAPE) or raw.max()>=len(lut): raise ValueError(f"invalid volume: {native}")
    volume=lut[raw].reshape(SHAPE); xyz=np.argwhere((volume>0)&(volume<20)); labels=volume[tuple(xyz.T)]; source_count=len(xyz)
    if limit and len(xyz)>limit:
        selected=np.linspace(0,len(xyz)-1,limit,dtype=np.int64); xyz=xyz[selected]; labels=labels[selected]
    centers=np.array([0.,-25.6,-2.])+(.5+xyz)*.2
    native_rel=Path("source")/f"{identifier}.label"; display_rel=Path("display")/f"{identifier}.json"
    (root/native_rel).parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(native,root/native_rel)
    write(root/display_rel,{"voxel_size_xyz":[.2,.2,.2],"source_point_count":source_count,
        "exported_point_count":len(xyz),"display_downsampled":len(xyz)<source_count,
        "points":[[round(float(x),3),round(float(y),3),round(float(z),3),int(label)] for (x,y,z),label in zip(centers,labels)]})
    return {"id":identifier,"role":role,"format":"voxel_points_json","path":display_rel.as_posix(),
        "native_path":native_rel.as_posix(),"native_dtype":"uint16","native_shape_xyz":list(SHAPE),
        "native_axis_order":["x","y","z"],"native_sha256":digest(root/native_rel)}
def main():
    p=argparse.ArgumentParser(); p.add_argument("--task",choices=["generation","inpainting"],required=True); p.add_argument("--output",type=Path,required=True)
    p.add_argument("--sample-id",required=True); p.add_argument("--native",type=Path,nargs="+",required=True); p.add_argument("--semantic-kitti-yaml",type=Path,required=True)
    p.add_argument("--checkpoint-name",required=True); p.add_argument("--checkpoint-sha256",required=True)
    p.add_argument("--ae-checkpoint-name",required=True); p.add_argument("--ae-checkpoint-sha256",required=True)
    p.add_argument("--inference-log",type=Path,
        help="original generation/inpainting run JSON to retain as source/run.json")
    p.add_argument("--max-display-points",type=int,default=120000); a=p.parse_args()
    expected=1 if a.task=="generation" else 6
    if len(a.native)!=expected: p.error(f"{a.task} requires {expected} native files")
    if a.output.exists() and any(a.output.iterdir()): raise RuntimeError("output directory must be empty")
    a.output.mkdir(parents=True,exist_ok=True); lut,labels=mapping(a.semantic_kitti_yaml); states=[]
    if a.task=="generation": states.append(state(a.native[0],a.output,"seed-0000","output",lut,a.max_display_points))
    else:
        states.append(state(a.native[0],a.output,"condition","condition",lut,a.max_display_points))
        states.extend(state(path,a.output,f"output-seed-{seed:04d}","output",lut,a.max_display_points) for seed,path in enumerate(a.native[1:]))
    (a.output/"source").mkdir(exist_ok=True); shutil.copyfile(HERE/"configs/semkitti-paper.json",a.output/"source/semkitti-paper.json")
    if a.inference_log:
        shutil.copyfile(a.inference_log,a.output/"source/run.json")
    else:
        write(a.output/"source/run.json",{"task":a.task,"sample_id":a.sample_id,
            "warning":"original inference log was not supplied to the exporter",
            "diffusion_checkpoint":{"name":a.checkpoint_name,"sha256":a.checkpoint_sha256},
            "autoencoder_checkpoint":{"name":a.ae_checkpoint_name,"sha256":a.ae_checkpoint_sha256}})
    write(a.output/"source/export.json",{"exported_at_utc":datetime.now(timezone.utc).isoformat(),
        "exporter":"methods/semcity/export_sample.py","max_display_points":a.max_display_points,
        "display_only_thinning":True,"native_files_retained_in_full":True})
    regions=[] if a.task=="generation" else [{"id":"inpaint-mask","state_id":"condition","role":"mask","min_xyz":[18.4,-4.2,-2.0],"max_xyz":[25.4,-.4,4.4],"native_bounds_half_open_xyz":[[92,127],[107,126],[0,32]]}]
    write(a.output/"manifest.json",{"schema_version":"1.0","method":"semcity","sample_id":a.sample_id,"task":a.task,
        "provenance":{"dataset":"SemanticKITTI","code_version":"5d317202a662df312a8db8f919ae436e5573e03b",
            "weights":{"name":a.checkpoint_name,"sha256":a.checkpoint_sha256},
            "autoencoder":{"name":a.ae_checkpoint_name,"sha256":a.ae_checkpoint_sha256},
            "config_path":"source/semkitti-paper.json","log_path":"source/run.json"},
        "coordinates":{"unit":"m","handedness":"right","up":"+Z","grid_min_xyz":[0,-25.6,-2],"extent_xyz":[51.2,51.2,6.4],"conversion":"center = grid_min + (index_xyz + 0.5) * 0.2"},"labels":labels,"states":states,"regions":regions})
    print(a.output/"manifest.json")
if __name__=="__main__": main()
