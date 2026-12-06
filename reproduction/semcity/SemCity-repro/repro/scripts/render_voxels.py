#!/usr/bin/env python3
"""Frozen pyrender protocol for real/generated SemanticKITTI label volumes.

The paper names pyrender but does not publish camera parameters.  This script
freezes those otherwise missing degrees of freedom so every project run is
comparable; it must not be described as an author-supplied renderer.
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import numpy as np
import yaml
from common import GRID_SHAPE,ROOT,write_json

FORMAL_WIDTH=2048
FORMAL_HEIGHT=1440


def look_at(eye, target, up):
    eye=np.asarray(eye,float); target=np.asarray(target,float); up=np.asarray(up,float)
    z=(eye-target); z/=np.linalg.norm(z); x=np.cross(up,z); x/=np.linalg.norm(x); y=np.cross(z,x)
    pose=np.eye(4); pose[:3,:3]=np.column_stack([x,y,z]); pose[:3,3]=eye; return pose


def palette_and_map():
    cfg=yaml.safe_load((ROOT/"dataset/semantic-kitti.yaml").read_text())
    max_key=max(cfg["learning_map"]); lut=np.full(max_key+1,255,dtype=np.uint16)
    for raw,learn in cfg["learning_map"].items(): lut[raw]=learn
    colors={}
    for learn,raw in cfg["learning_map_inv"].items():
        b,g,r=cfg["color_map"][raw]; colors[int(learn)]=np.array([r,g,b,255],dtype=np.uint8)
    return lut,colors


def render(path: Path,target: Path,renderer,lut,colors,max_voxels:int,width:int,height:int):
    import pyrender, trimesh
    raw=np.fromfile(path,dtype=np.uint16)
    if raw.size!=np.prod(GRID_SHAPE): raise ValueError(f"{path}: wrong volume size")
    if raw.max()>=len(lut): raise ValueError(f"{path}: unknown raw label {raw.max()}")
    labels=lut[raw].reshape(GRID_SHAPE)
    invalid_path=path.with_suffix(".invalid")
    if invalid_path.is_file():
        packed=np.fromfile(invalid_path,dtype=np.uint8)
        invalid=np.unpackbits(packed,bitorder="big")[:np.prod(GRID_SHAPE)].reshape(GRID_SHAPE)
        labels[invalid.astype(bool)]=255
    scene=pyrender.Scene(bg_color=[255,255,255,255],ambient_light=[.65,.65,.65])
    for label in range(1,20):
        xyz=np.argwhere(labels==label)
        if not len(xyz): continue
        if max_voxels > 0 and len(xyz)>max_voxels:
            xyz=xyz[np.linspace(0,len(xyz)-1,max_voxels,dtype=np.int64)]
        centers=np.array([0.,-25.6,-2.])+(.5+xyz)*.2; poses=np.repeat(np.eye(4)[None],len(xyz),axis=0); poses[:,:3,3]=centers
        cube=trimesh.creation.box(extents=(.2,.2,.2)); color=colors[label]/255.
        material=pyrender.MetallicRoughnessMaterial(baseColorFactor=color,metallicFactor=0,roughnessFactor=1)
        scene.add(pyrender.Mesh.from_trimesh(cube,material=material,poses=poses,smooth=False))
    # Preserve one world-space metre per pixel on both axes at the paper's
    # 2048x1440 aspect ratio.
    camera=pyrender.OrthographicCamera(xmag=31.0*width/height,ymag=31.0); pose=look_at([62,-58,46],[25.6,0,1],[0,0,1])
    scene.add(camera,pose=pose); light=pyrender.DirectionalLight(color=np.ones(3),intensity=2.2); scene.add(light,pose=pose)
    image,_=renderer.render(scene,flags=pyrender.RenderFlags.RGBA); target.parent.mkdir(parents=True,exist_ok=True)
    from PIL import Image
    Image.fromarray(image[:,:,:3]).save(target)


def main() -> int:
    parser=argparse.ArgumentParser(); source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input",type=Path,nargs="+")
    source.add_argument("--validation-root",type=Path,help="select sequence 08 frames with frame_id % 5 == 0")
    source.add_argument("--generation-root",type=Path,help="select seed-0000 through seed-0814 generated labels")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--width",type=int,default=FORMAL_WIDTH); parser.add_argument("--height",type=int,default=FORMAL_HEIGHT)
    parser.add_argument("--max-voxels-per-class",type=int,default=0,
        help="0 renders every occupied voxel; nonzero is diagnostic-only and invalid for formal metrics")
    parser.add_argument("--num-shards",type=int,default=1)
    parser.add_argument("--shard-index",type=int,default=0)
    args=parser.parse_args()
    if args.num_shards<1 or not 0<=args.shard_index<args.num_shards: parser.error("invalid shard index/count")
    if args.width<1 or args.height<1: parser.error("width and height must be positive")
    inputs=args.input
    if args.validation_root:
        inputs=sorted(path for path in (args.validation_root/"08/voxels").glob("*.label") if int(path.stem)%5==0)
        if len(inputs)!=815: raise RuntimeError(f"Expected 815 validation labels, got {len(inputs)}")
    elif args.generation_root:
        inputs=sorted(args.generation_root.glob("seed-*/generated.label"))
        expected=[f"seed-{seed:04d}" for seed in range(815)]
        if len(inputs)!=815 or [path.parent.name for path in inputs]!=expected:
            raise RuntimeError("Expected exactly generation seed-0000 through seed-0814")
    os.environ.setdefault("PYOPENGL_PLATFORM","egl"); import pyrender
    lut,colors=palette_and_map(); renderer=pyrender.OffscreenRenderer(args.width,args.height)
    try:
        assigned=[(index,path) for index,path in enumerate(inputs) if index%args.num_shards==args.shard_index]
        for completed,(index,path) in enumerate(assigned,1):
            render(path,args.output/f"{index:06d}.png",renderer,lut,colors,args.max_voxels_per_class,args.width,args.height)
            if completed==1 or completed%50==0: print(f"shard {args.shard_index}: rendered {completed}/{len(assigned)}",flush=True)
    finally: renderer.delete()
    if args.shard_index==0:
        import trimesh
        write_json(args.output/"render_protocol.json",{"renderer":"pyrender","versions":{"pyrender":pyrender.__version__,"trimesh":trimesh.__version__},"resolution_hw":[args.height,args.width],
            "camera":{"type":"orthographic","xmag":31.0*args.width/args.height,"ymag":31.0,"eye":[62,-58,46],"target":[25.6,0,1],"equal_pixel_scale":True},
            "max_voxels_per_class":args.max_voxels_per_class,"formal_metrics_eligible":args.max_voxels_per_class==0 and [args.height,args.width]==[FORMAL_HEIGHT,FORMAL_WIDTH],
            "image_count":len(inputs),
            "invalid_voxels":"masked when a sibling .invalid file exists",
            "resolution_source":"SemCity paper Table 1 states 1440 x 2048.",
            "disclosure":"Paper does not publish camera parameters; this is the frozen project protocol, not an author-supplied renderer."})
    return 0
if __name__=="__main__": raise SystemExit(main())
