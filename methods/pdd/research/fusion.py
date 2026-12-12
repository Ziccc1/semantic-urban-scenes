import sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from metrics import align_to_fine, clipped_window

FINE=(256,256,16)
OFFSETS=tuple((x,y) for y in (128,64,0) for x in (0,64,128))
def require(condition,message):
    if not condition: raise ValueError(message)

def center_clipped(tiles,offsets):
    """Apply the frozen F00 weight and first-tile tie behavior to clipped tiles."""
    out=np.zeros(FINE,np.uint8)
    owner=np.full(FINE[:2],-1,np.int16)
    best=np.zeros(FINE[:2],np.int32)
    edge=np.minimum(np.arange(128)+1,128-np.arange(128))
    weight=edge[:,None]*edge[None,:]
    for idx,(tile,origin) in enumerate(zip(tiles,offsets,strict=True)):
        win=clipped_window(origin,tile.shape,out.shape)
        if win is None:
            continue
        dst,src=win
        view=weight[src]
        take=view>best[dst]
        best[dst][take]=view[take]
        owner[dst][take]=idx
        out[dst][take]=tile[src][take]
    require((owner>=0).all(),"Missing F00 owner")
    return out,owner

def allowed_repair_area(center, road):
    candidates = ~center.any(axis=2) & (ndi.distance_transform_edt(road) >= 3)
    labels, _ = ndi.label(candidates, structure=np.ones((3, 3), bool))
    allowed = np.zeros_like(candidates)
    for i, extent in enumerate(ndi.find_objects(labels), 1):
        if any(s.start < 2 or s.stop > 254 for s in extent):
            continue
        region = labels == i
        if region.sum() > 16:
            continue
        ring = ndi.binary_dilation(region, np.ones((3, 3), bool)) & ~region
        if ring.any() and ((center == 6).any(axis=2) & ring).sum()/ring.sum() >= .8:
            allowed |= region
    return allowed

def support_repair(grid,owner,tiles,road,strict_stack=False):
    output=grid.copy();new_owner=owner.copy()
    support=np.zeros((256,256,16),np.uint8)
    for tile,(x,y) in zip(tiles,OFFSETS):
        road_z=tile==6
        road_only=((tile==0)|road_z).all(axis=2)
        road_z &= road_only[:,:,None]
        support[x:x+128,y:y+128]+=ndi.maximum_filter1d(road_z.astype(np.uint8),size=3,axis=2,mode='constant')
    empty=~(grid!=0).any(axis=2)
    interior=ndi.distance_transform_edt(road)>=3
    components,n=ndi.label(empty&interior,structure=np.ones((3,3),int))
    repairs=[];eligible=0
    for label in range(1,n+1):
        xs,ys=np.where(components==label)
        if len(xs)>16 or xs.min()<2 or ys.min()<2 or xs.max()>253 or ys.max()>253:continue
        region=components==label;ring=ndi.binary_dilation(region,structure=np.ones((3,3),bool))&~region
        if not ring.any() or ((grid==6).any(axis=2)&ring).sum()/ring.sum()<.8:continue
        modal_column=None
        if strict_stack:
            ring_road=ring&(grid==6).any(axis=2)
            stacks,counts=np.unique(grid[ring_road]==6,axis=0,return_counts=True)
            mode=int(np.argmax(counts))
            if counts[mode]/counts.sum()<.75:continue
            modal_column=np.where(stacks[mode],6,0).astype(np.uint8)
        eligible+=len(xs)
        for gx,gy in zip(xs,ys):
            choices=[]
            for i,(tile,(x,y)) in enumerate(zip(tiles,OFFSETS)):
                if not (x<=gx<x+128 and y<=gy<y+128):continue
                lx,ly=gx-x,gy-y;column=tile[lx,ly];zs=np.flatnonzero(column==6)
                if not len(zs) or not np.isin(column,[0,6]).all():continue
                if strict_stack and not np.array_equal(column,modal_column):continue
                if np.max(support[gx,gy,zs])<2:continue
                geometry=min(lx+1,128-lx)*min(ly+1,128-ly)
                choices.append((int(np.max(support[gx,gy,zs])),geometry,i,column))
            if choices and (not strict_stack or len(choices)>=2):
                _,_,i,column=max(choices,key=lambda c:c[:3])
                output[gx,gy]=column;new_owner[gx,gy]=i
                repairs.append({'xy':[int(gx),int(gy)],'source_tile':i,'road_z':np.flatnonzero(column==6).tolist()})
    assert np.array_equal(output[~empty],grid[~empty])
    return output,new_owner,{'eligible_small_empty_columns':eligible,'replaced_columns':len(repairs),'repairs':repairs}

def verify(grid,owner,base,tiles):
    assert set(np.unique(owner))<=set(range(10))
    assert np.array_equal(grid[owner==9],base[owner==9])
    for i,(tile,(x,y)) in enumerate(zip(tiles,OFFSETS)):
        owned=owner[x:x+128,y:y+128]==i
        assert np.array_equal(grid[x:x+128,y:y+128][owned],tile[owned])

ROAD = 6
NUM_LABELS = 11


def edge_weights(xy):
    x, y = (np.arange(n) for n in xy)
    dx = np.minimum(x, xy[0]-1-x)
    dy = np.minimum(y, xy[1]-1-y)
    return 1 + np.minimum(dx[:, None], dy[None, :])


def weighted_vote(tiles, offsets, center):
    """Categorical XYZ label weight sums; local XY geometry supplies weights."""
    if center.ndim != 3 or not np.isin(center, np.arange(NUM_LABELS)).all():
        raise ValueError("Center tie reference must be an XYZ volume of learning IDs 0–10")
    votes = np.zeros((*center.shape, NUM_LABELS), np.int32)
    for tile, (x, y) in zip(tiles, offsets, strict=True):
        if tile.ndim != 3 or tile.shape[-1] != center.shape[-1] or not np.isin(tile, np.arange(NUM_LABELS)).all():
            raise ValueError("Each tile must cover all Z and use learning IDs 0–10")
        window = clipped_window((x, y), tile.shape, center.shape)
        if window is None:
            continue
        dst, src = window
        labels = tile[src].astype(np.intp, copy=False)[..., None]
        values = votes[dst]
        weight = edge_weights(tile.shape[:2])[src][:, :, None, None]
        current = np.take_along_axis(values, labels, axis=-1)
        np.put_along_axis(values, labels, current + weight, axis=-1)
    best = votes.max(axis=-1)
    if not (best > 0).all():
        raise ValueError("Weighted vote has uncovered XYZ voxels")
    center_weight = np.take_along_axis(votes, center.astype(np.intp)[..., None], axis=-1)[..., 0]
    ordered = votes.argmax(axis=-1)
    winner = np.where(center_weight == best, center, ordered).astype(np.uint8)
    tied = (votes == best[..., None]).sum(axis=-1) > 1
    return winner, tied


def coarse_road_on_fine(s1, scene_shape):
    return align_to_fine((s1 == ROAD).any(axis=2)[..., None], (*scene_shape[:2], 1))[..., 0]


def road_constraint(base, tiles, offsets, coarse, s2_road, *, enabled):
    """Apply the same historical support kernel to either base, using S1 ∩ S2."""
    if not enabled:
        return base, None, None
    if tuple(map(tuple, offsets)) != OFFSETS or base.shape != (256, 256, 16) or s2_road.shape != base.shape[:2]:
        raise ValueError("The historical repair kernel requires the archived domain geometry")
    candidate = coarse_road_on_fine(coarse, base.shape) & s2_road
    # Sentinel 9 allows a base column to be a vote composite. Every amended
    # column has a real tile index and is verified byte-for-byte against that tile.
    owner = np.full(base.shape[:2], 9, np.int16)
    output, owner, trace = support_repair(base, owner, tiles, candidate, strict_stack=False)
    verify(output, owner, base, tiles)
    return output, owner, trace


def verify_repair(base, result, candidate, trace, support):
    allowed = allowed_repair_area(base, candidate)
    changed = result != base
    edited = changed.any(axis=2)
    described = np.zeros_like(edited)
    for row in trace["repairs"]:
        described[tuple(row["xy"])] = True
    checks = {
        "trace_equals_edited_columns": bool(np.array_equal(edited, described)),
        "trace_eligible_columns_match": int(allowed.sum()) == trace["eligible_small_empty_columns"],
        "trace_count_match": int(edited.sum()) == trace["replaced_columns"],
        "no_nonempty_base_columns_changed": not bool((edited & base.any(axis=2)).any()),
        "no_outside_allowed_columns_changed": not bool((edited & ~allowed).any()),
        "all_changed_voxels_are_native_road": bool(np.all((result[changed] == ROAD) & support[changed]))
    }
    if not all(checks.values()):
        raise ValueError(f"Road repair violated its input-only eligibility contract: {checks}")
    return allowed, checks


def tile_fingerprint(tile_hashes, offsets, mask_hash, condition_hashes):
    """Shared identity supplied to each experiment cell, independent of output."""
    import hashlib
    import json
    payload = json.dumps({"tile_sha256_in_order": tile_hashes, "offsets_xy": offsets,
                          "evaluation_mask_sha256": mask_hash, "condition_sha256": condition_hashes},
                         sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("ascii")).hexdigest()
