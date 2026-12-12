"""Official pose projection plus the pinned SSD oriented-window screen."""
from itertools import product
from pathlib import Path
import sys

import numpy as np
from shapely.geometry import Polygon

from ssd_coordinate_kernels import rigid, footprint_gaps

DENSITIES = ("Heavy","Light","Medium")


def load_pose_table(path):
    rows = np.loadtxt(path, ndmin=2)
    if rows.shape != (1800,12) or not np.isfinite(rows).all():
        raise ValueError(f"Expected 1800 finite row-major 3x4 poses in {path}")
    poses = rows.reshape(-1,3,4)
    linear = poses[:,:,:3]
    if not (np.allclose(linear@linear.transpose(0,2,1),np.eye(3),atol=0.002) and
            np.allclose(np.linalg.det(linear),1,atol=0.002)):
        raise ValueError(f"Non-rigid pose in {path}")
    return poses


def registration_hypotheses(town, record):
    pairs=record["pairs"]
    def t(a,b,refit=False):
        v=pairs[f"{town}_{a}_to_{town}_{b}"]
        if refit:
            v=v["independent_heldout_refit"]
        return rigid(v["yaw_degrees"], v["translation_m"])
    base=np.eye(3)
    if town=="Town07":
        light=t("Light","Heavy")
        light_check=t("Light","Heavy",True)
        return {"direct_fit":{"Heavy":base,"Light":light,"Medium":t("Medium","Heavy")},
                "via_light_fit":{"Heavy":base,"Light":light,"Medium":light@t("Medium","Light")},
                "via_light_refit":{"Heavy":base,"Light":light_check,"Medium":light_check@t("Medium","Light",True)}}
    medium=t("Medium","Heavy")
    refit=t("Medium","Heavy",True)
    return {"stable_spanning_tree":{"Heavy":base,"Medium":medium,"Light":medium@np.linalg.inv(t("Medium","Light"))},
            "independent_refit_tree":{"Heavy":base,"Medium":refit,"Light":refit@np.linalg.inv(t("Medium","Light",True))},
            "direct_fit":{"Heavy":base,"Medium":medium,"Light":t("Light","Heavy")}}


def project(poses, bounds, chart, z=0.0):
    lo,hi=np.asarray(bounds)
    xyz=np.array([[lo[0],lo[1],z],[hi[0],lo[1],z],[hi[0],hi[1],z],[lo[0],hi[1],z]])
    local=xyz@poses[:,:2,:3].transpose(0,2,1)+poses[:,None,:2,3]
    poly=local@chart[:2,:2].T+chart[:2,2]
    center=poly.mean(axis=1)
    heading=poses[:,:2,0]@chart[:2,:2].T
    heading=heading/np.linalg.norm(heading,axis=1)[:,None]
    left=np.stack((-heading[:,1],heading[:,0]),axis=1)
    return poly,center,np.stack((heading,left),axis=1)


def axes(poly):
    edges=np.stack((poly[:,1]-poly[:,0], poly[:,3]-poly[:,0]),axis=1)
    n=np.stack((-edges[:,:,1],edges[:,:,0]),axis=2)
    return n/np.linalg.norm(n,axis=2)[...,None]


def full_sat(a,b):
    """Largest separating-axis gap for two batches of projected quadrilaterals."""
    def directed(first,second):
        normal=axes(first)
        self_proj=np.einsum("nac,npc->nap",normal,first)
        other=np.einsum("nac,mpc->nmap",normal,second)
        lo,hi=other.min(axis=-1),other.max(axis=-1)
        return np.maximum(lo-self_proj.max(axis=-1)[:,None,:],
                          self_proj.min(axis=-1)[:,None,:]-hi).max(axis=2)
    return np.maximum(directed(a,b),directed(b,a).T)


def gaps(a,b):
    poly, center, orient=a
    p2,c2,o2=b
    return full_sat(poly,p2),footprint_gaps(center,orient,c2,o2)


def exact_pair(a,b):
    sat,ssd=gaps(a,b)
    x,y=Polygon(a[0][0]),Polygon(b[0][0])
    return {"sat_gap_m":float(sat[0,0]),"team_heading_gap_m":float(ssd[0,0]),
            "overlap_m2":x.intersection(y).area,"distance_m":x.distance(y),
            "gate_gap_m":float(min(sat[0,0],ssd[0,0]))}


def pose_envelope(pose,bounds,chart):
    return {str(z):project(pose,bounds,chart,z)[0][0].tolist() for z in (bounds[0][2],0.,bounds[1][2])}
