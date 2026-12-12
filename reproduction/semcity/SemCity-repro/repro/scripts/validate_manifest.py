#!/usr/bin/env python3
from __future__ import annotations
import argparse,hashlib,json,re
from pathlib import Path


GRID_BYTES=256*256*32*2
EXPECTED_IDS={
    "generation":["seed-0000"],
    "inpainting":["condition",*[f"output-seed-{seed:04d}" for seed in range(5)]],
    "formal-local-editing":["condition",*[f"original-seed-{seed:04d}" for seed in range(3)],
                            *[f"corrected-seed-{seed:04d}" for seed in range(3)],
                            "diff-original-seed-0002","diff-correction-seed-0002"],
    "sequential-overlap":["condition","edit-a","direct-b","a-then-b","diff-order","diff-second-edit"],
}


def digest(path:Path)->str:
    value=hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b""): value.update(chunk)
    return value.hexdigest()


def main()->int:
    parser=argparse.ArgumentParser(); parser.add_argument("manifest",type=Path); args=parser.parse_args()
    manifest=json.loads(args.manifest.read_text(encoding="utf-8")); errors=[]
    if manifest.get("schema_version")!="1.0" or manifest.get("method")!="semcity": errors.append("schema/method mismatch")
    task=manifest.get("task"); coords=manifest.get("coordinates",{})
    if (coords.get("unit"),coords.get("handedness"),coords.get("up"),coords.get("grid_min_xyz"),coords.get("extent_xyz")) != ("m","right","+Z",[0,-25.6,-2],[51.2,51.2,6.4]): errors.append("coordinate contract mismatch")
    if [entry.get("id") for entry in manifest.get("labels",[])] != list(range(20)): errors.append("label contract mismatch")
    weights=manifest.get("provenance",{}).get("weights",{})
    if not weights.get("name") or not re.fullmatch(r"[0-9a-f]{64}",weights.get("sha256","")): errors.append("checkpoint provenance mismatch")
    autoencoder=manifest.get("provenance",{}).get("autoencoder",{})
    if not autoencoder.get("name") or not re.fullmatch(r"[0-9a-f]{64}",autoencoder.get("sha256","")): errors.append("autoencoder provenance mismatch")
    ids=set()
    for state in manifest.get("states",[]):
        if state.get("id") in ids: errors.append("duplicate state id")
        ids.add(state.get("id"))
        resolved={}
        for key in ("path","native_path"):
            value=state.get(key)
            if not value or Path(value).is_absolute() or ".." in Path(value).parts or not (args.manifest.parent/value).is_file(): errors.append(f"invalid {key}: {value}")
            else: resolved[key]=args.manifest.parent/value
        native=resolved.get("native_path"); display=resolved.get("path")
        if native and (native.stat().st_size!=GRID_BYTES or digest(native)!=state.get("native_sha256")): errors.append(f"native size/hash mismatch: {native}")
        if display:
            try:
                payload=json.loads(display.read_text(encoding="utf-8")); points=payload.get("points",[])
                if payload.get("exported_point_count")!=len(points) or payload.get("source_point_count",0)<len(points): errors.append(f"display count mismatch: {display}")
                if any(len(point)!=4 or not 1<=point[3]<=19 for point in points): errors.append(f"display point mismatch: {display}")
            except (OSError,ValueError,TypeError) as exc: errors.append(f"invalid display JSON {display}: {exc}")
    expected=EXPECTED_IDS.get(task)
    if expected is None or [state.get("id") for state in manifest.get("states",[])]!=expected: errors.append("task/state contract mismatch")
    if task=="inpainting":
        roles={x.get("role") for x in manifest.get("states",[])}
        if not {"condition","output"}<=roles or not manifest.get("regions"): errors.append("inpainting contract incomplete")
        region=manifest.get("regions",[{}])[0]
        if region.get("native_bounds_half_open_xyz") != [[92,127],[107,126],[0,32]]: errors.append("inpainting mask mismatch")
    if task=="formal-local-editing":
        roles={x.get("role") for x in manifest.get("states",[])}
        if not {"condition","output"}<=roles or not manifest.get("regions"): errors.append("formal local-editing contract incomplete")
    if task=="sequential-overlap":
        roles={x.get("role") for x in manifest.get("states",[])}
        if not {"condition","output","difference"}<=roles or len(manifest.get("regions",[]))!=2: errors.append("sequential overlap contract incomplete")
    for field in ("config_path","log_path"):
        value=manifest.get("provenance",{}).get(field)
        if not value or not (args.manifest.parent/value).is_file(): errors.append(f"missing provenance {field}")
    if errors:
        print("\n".join("ERROR: "+e for e in errors)); return 1
    print(f"OK: {args.manifest}"); return 0
if __name__=="__main__": raise SystemExit(main())
