"""Run the frozen fusion kernels and prepare the accepted real-condition chain."""
import base64
import gzip
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import zipfile

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
from complete_coverage import save_native
from evaluate_factorial import quantify_changes, score_case
from fusion import ROAD, center_clipped as replay_center, coarse_road_on_fine, road_constraint, support_repair, verify, verify_repair, weighted_vote
from metrics import coverage_count, distance_to_edges, owner_edges
from refine_seams import OFFSETS
from run_pdd import UPSTREAM, sha256 as sha
from verify_chain import dense

SAMPLE = "Town10_Light-000609"
POLICIES = ("F00", "F10", "F01", "F11", "V3-reference")
S1, S2, FINE, TILE = (32,32,4), (64,64,8), (256,256,16), (128,128,16)

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def dump(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    temporary.replace(path)

def environment():
    env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    if "PDD_MODEL_PYTHONPATH" in env:
        env["PYTHONPATH"] = env["PDD_MODEL_PYTHONPATH"]
    return env

def load_sparse(path, shape):
    return dense(path,shape) if path.stat().st_size else np.zeros(shape,np.uint8)

def raw_class_support(tiles, offsets, shape, label):
    support = np.zeros(shape,dtype=np.uint8)
    for tile,(x,y) in zip(tiles,offsets):
        w,h = tile.shape[:2]
        support[x:x+w,y:y+h] += tile==label
    return support

ORIGIN = (-25.6, -25.6, -2.0)
EXTENT = (51.2, 51.2, 3.0)
COARSE_CONTRACT = {"axes": "XYZ", "up": "+Z", "unit": "m", "origin_xyz": list(ORIGIN),
                   "voxel_size_xyz": [1.6, 1.6, .75], "empty_id": 0, "unknown_id": None,
                   "labels": "PDD-CarlaSC-learning-0-10"}
SITE = ROOT
EXAMPLE = HERE/"sample/town10-light-000609.npz"
ARCHIVE = read(HERE/"sample/manifest.json")
PROTOCOL = {"evaluation":{"geometry":ARCHIVE["geometry"]},
            "fusion":{"sha256":ARCHIVE["fusion_sha256"],"exact_config":{"groups":ARCHIVE["fusion"]}}}
WEIGHT_DIR = Path(os.environ.get("PDD_WEIGHTS", str(ROOT/"weights/pdd"))).resolve()
SETTINGS = {**ARCHIVE["sampling"],
            "python":os.environ.get("PDD_PYTHON",sys.executable),
            "weights":{k:{**w,"path":str(Path(os.environ.get("PDD_WEIGHT_"+k.upper(), str(WEIGHT_DIR/w["file"]))).resolve())}
                       for k,w in ARCHIVE["weights"].items()}}
COARSE_REF = {"sha256":ARCHIVE["references"]["coarse_npy"]}

def archive_inputs():
    if sha(EXAMPLE)!=ARCHIVE["bundle_sha256"]:
        raise ValueError("000609 原生输入包 SHA-256 校验失败。")
    with np.load(EXAMPLE,allow_pickle=False) as bundle:
        return {name:bundle[name] for name in bundle.files}

def masks_for(owner, coverage):
    dist = distance_to_edges(*owner_edges(owner), ARCHIVE["geometry"]["fine_xyz_step_m"][:2])
    return {"all":coverage>0,"G2_seam":dist<=.4+1e-7,
            "G2_control":(dist>=1.6-1e-7)&(dist<=2+1e-7),"G2_outside_seam":dist>.4+1e-7}

MAX_NPY = 36 * 1024


def decode_coarse(encoded, coordinates):
    if coordinates != COARSE_CONTRACT:
        raise ValueError("请确认 XYZ 轴序、米制原点、体素尺寸和 PDD 标签约定。")
    if not isinstance(encoded, str) or not 0 < len(encoded) <= (MAX_NPY + 2) // 3 * 4:
        raise ValueError("仅支持不超过 36 KiB 的单个 .npy 文件。")
    try:
        data = base64.b64decode(encoded, validate=True)
        stream = io.BytesIO(data)
        if np.lib.format.read_magic(stream) != (1, 0):
            raise ValueError("请使用 NumPy v1 .npy 格式。")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream, max_header_size=1024)
    except (EOFError, SyntaxError, ValueError, TypeError, OverflowError) as exc:
        raise ValueError("无效的 NumPy v1 .npy 文件。") from exc
    if shape != S1 or dtype not in (np.dtype("uint8"), np.dtype("<i8")) or fortran:
        raise ValueError("要求 C 顺序 uint8 或小端 int64，形状为 (32, 32, 4)，轴序为 XYZ。")
    if len(data) > MAX_NPY or len(data) - stream.tell() != np.prod(S1) * dtype.itemsize:
        raise ValueError("数组数据长度与声明尺寸不一致。")
    result = np.frombuffer(data, dtype, offset=stream.tell()).reshape(S1)
    if result.min() < 0 or result.max() > 10:
        raise ValueError("仅支持 PDD 标签 0–10。0 是空闲，未知（如 255）必须由数据提供者显式处理。")
    return result.astype(np.uint8), sha256(data).hexdigest()


def read_builtin():
    return archive_inputs()["coarse"]

def verify_sampling_files(full=False):
    if (SETTINGS["denoising_steps_per_stage"] != 100 or SETTINGS["main_seed"] != 20261015
            or not SETTINGS["deterministic"] or SETTINGS["S3_seed_offset"] != 2_000_000
            or OFFSETS != tuple((x, y) for y in (128, 64, 0) for x in (0, 64, 128))):
        raise ValueError("采样协议与已验收入口不一致。")
    if not Path(SETTINGS["python"]).is_file():
        raise ValueError("缺少冻结推理环境 myenv。")
    files = {}
    for stage, entry in SETTINGS["weights"].items():
        path = Path(entry["path"])
        if not path.is_file():
            raise ValueError(f"缺少 {stage.upper()} 模型权重 {entry['file']}。请参阅 README 并设置 PDD_WEIGHTS。")
        if path.stat().st_size != entry["bytes"] or (full and sha(path) != entry["sha256"]):
            raise ValueError(f"{stage.upper()} 权重校验失败。")
    for name in ("infer_s_1_to_s_2.yaml", "infer_s_2_to_s_3.yaml"):
        path = UPSTREAM/"configs"/name
        if not path.is_file():
            raise ValueError("缺少 PDD 上游配置。请设置 PDD_UPSTREAM。")
        if yaml.safe_load(path.read_text(encoding="utf-8"))["diffusion_steps"] != 100:
            raise ValueError(f"{name} 采样步数不一致。")
        files[name] = sha(path)
        if files[name] != ARCHIVE["preset_sha256"][name]:
            raise ValueError(f"{name} 与已验收的上游配置哈希不一致。")
    return files


def gpu_probe():
    source = ("import sys,json,torch,numpy,scipy,yaml,numba,dask.array,prettytable;"
              "assert torch.cuda.is_available();"
              "print(json.dumps(dict(python=sys.executable,torch=torch.__version__,cuda=torch.version.cuda,"
              "device=torch.cuda.get_device_name(),free_bytes=torch.cuda.mem_get_info()[0])))")
    reply = subprocess.check_output([SETTINGS["python"], "-B", "-c", source], env=environment(),
                                    text=True, encoding="utf-8", timeout=90)
    probe = json.loads(reply.strip().splitlines()[-1])
    if (probe["torch"] != "2.7.1+cu118" or probe["cuda"] != "11.8"
            or probe["free_bytes"] < 2 * 1024**3):
        raise ValueError("CUDA 环境或可用显存未达到历史运行门禁。")
    return probe


def prepare_chain(directory, coarse, identity):
    configs = verify_sampling_files()
    np.save(directory/"coarse.npy", coarse, allow_pickle=False)
    condition = directory/"condition"
    save_native(condition/"real_0.txt", coarse)
    data = directory/"loader"
    low, high = data/"coarse", data/"medium"
    loader_hashes = {}
    builtin = identity["source"] == SAMPLE
    if builtin:
        leaf = Path("Town10_Light/cartesian/evaluation_fine/quantized/000609.npy")
        arrays = archive_inputs()
        for target,key in ((low,"coarse_reference"),(high,"medium_reference")):
            destination = target/leaf
            destination.parent.mkdir(parents=True,exist_ok=True)
            np.save(destination,arrays[key],allow_pickle=False)
            digest = sha(destination)
            expected = ARCHIVE["references"]["coarse_npy" if key=="coarse_reference" else "medium_npy"]
            if digest != expected:
                raise ValueError(f"内置冻结加载器数组哈希不一致：{key}")
            loader_hashes[destination.relative_to(directory).as_posix()] = digest
        if sha(condition/"real_0.txt") != ARCHIVE["source_condition"]["S1"]:
            raise ValueError("000609 的真实 S1 条件序列化与归档不符。")
    else:
        leaf = Path("Input/cartesian/evaluation_fine/quantized/000000.npy")
        # Uploads lack a medium reference. Generation mode samples from the native TXT only.
        for target, array in ((low, coarse), (high, np.zeros(S2, np.uint8))):
            destination = target/leaf
            destination.parent.mkdir(parents=True)
            np.save(destination, array, allow_pickle=False)
            loader_hashes[destination.relative_to(directory).as_posix()] = sha(destination)
    python = SETTINGS["python"]
    seed = str(SETTINGS["main_seed"])
    weights = SETTINGS["weights"]
    medium = directory/"s2/generated/sample/Generated/result_0_0.txt"
    commands = {
        "S2": [python, "-B", str(HERE/"run_pdd.py"), "s2", "--checkpoint", weights["s2"]["path"],
               "--data", str(high), "--previous-data", str(low), "--condition", str(condition),
               "--run-dir", str(directory/"s2"), "--seed", seed, "--deterministic"],
        "S3": [python, "-B", str(HERE/"refine_seams.py"), "--checkpoint", weights["s3"]["path"],
               "--medium", str(medium), "--before", "center-control", "--output", str(directory/"s3-seam-v2"),
               "--seed", seed, "--deterministic"],
    }
    plan = {"identity": identity, "stages": list(commands), "commands": commands,
            "condition_sha256": sha(condition/"real_0.txt"), "array_sha256": sha(directory/"coarse.npy"),
            "coordinates": COARSE_CONTRACT, "checkpoints": {k: v["sha256"] for k, v in weights.items()},
            "preset_hashes": configs, "protocol_sha256": ARCHIVE["source_protocol_sha256"], "seed": int(seed),
            "diffusion_steps": 100, "deterministic": True, "S3_seed": int(seed) + SETTINGS["S3_seed_offset"],
            "S3_offsets_xy": OFFSETS, "S3_context_width_xy": 8, "estimated_timeout_s": 600,
            "loader_medium_role": "frozen medium reference for original loader and diagnostics" if builtin else
                                  "shape-only carrier; never a reference or sampling condition",
            "loader_hashes": loader_hashes}
    dump(directory/"plan.json", plan)
    return plan


def render_blob(directory, name, array):
    raw = np.asarray(array, dtype=np.uint8, order="C").tobytes()
    path = directory/(name + ".u8.gz")
    payload = gzip.compress(raw, mtime=0)
    path.write_bytes(payload)
    return {"id": directory.name+"/"+name, "path": path.name, "shape": list(array.shape),
            "origin_xyz": ORIGIN, "voxel_size_xyz": [e/n for e,n in zip(EXTENT, array.shape)],
            "decoded_sha256": sha256(raw).hexdigest(), "sha256": sha256(payload).hexdigest()}


def platform_manifest(directory, summary):
    labels = read(SITE/"docs/project-site/pdd/data/manifest.json")["labels"]
    states = []
    for stage, role, name in (("S1","coarse","coarse.npy"), ("S2","medium","medium.npy"), ("S3","fine","result.npy")):
        array = np.load(directory/name, allow_pickle=False)
        step = [e/n for e,n in zip(EXTENT,array.shape)]
        xyz = np.argwhere(array)
        points = np.column_stack((np.round(np.array(ORIGIN) + (xyz+.5)*step, 8), array[tuple(xyz.T)]))
        display = directory/(stage + ".points.json")
        # Use the team v1 points representation for export and the lossless dense gzip for live rendering.
        body = {"voxel_size_xyz":step, "points":[[x,y,z,int(label)] for x,y,z,label in points.tolist()]}
        display.write_text(json.dumps(body,separators=(",",":")),encoding="utf-8")
        states.append({"id":stage, "role":role, "format":"voxel_points_json", "path":display.name, "native_path":name,
                       "native_sha256":sha(directory/name), "shape_xyz":list(array.shape), "axis_order":"XYZ",
                       "origin_xyz":ORIGIN, "voxel_size_xyz":step})
    fusion_run = summary["kind"] == "fusion"
    provenance = read(directory/("inputs.json" if fusion_run else "plan.json"))
    source = provenance["sample"] if fusion_run else provenance["identity"]["source"]
    dump(directory/"manifest.json", {"schema_version":"1.0", "method":"pdd", "sample_id":directory.name,
         "task":"reconstruction", "provenance":{"dataset":"CarlaSC" if source == SAMPLE else "user_supplied_pdd_coarse",
         "code_version":"PDD-5.1 sha256:"+sha(HERE/"experiment.py"), "weights":provenance.get("weights", provenance.get("checkpoints")),
         "config_path":"inputs.json" if fusion_run else "plan.json", "log_path":"experiment.log"},
         "coordinates":{"axis_order":"XYZ", "up":"+Z", "handedness":"right", "unit":"m",
                        "voxel_position":"physical center = grid origin + (index + 0.5) * voxel size"},
         "labels":labels, "states":states})


def package(directory, summary):
    platform_manifest(directory, summary)
    artifacts = {}
    for path in sorted(directory.rglob("*")):
        relative = path.relative_to(directory)
        if (not path.is_file() or path.name in ("task.json", "result.json", "result.zip")
                or "loader" in relative.parts or "GroundTruth" in relative.parts or "GroundTruthFusion" in relative.parts):
            continue
        artifacts[relative.as_posix()] = {"bytes":path.stat().st_size, "sha256":sha(path)}
    summary.update(artifacts=artifacts)
    dump(directory/"result.json", summary)
    with zipfile.ZipFile(directory/"result.zip", "x", zipfile.ZIP_DEFLATED, compresslevel=4) as archive:
        for name in (*artifacts, "result.json"):
            archive.write(directory/name, name)
    return {"summary": summary, "archive_sha256": sha(directory/"result.zip")}


def current_fusion_inputs(parent):
    result = read(parent/"result.json")
    if result["kind"] != "refinement" or result["source"] != SAMPLE:
        raise ValueError("该任务没有可评价的 000609 原生子块。")
    def native(relative):
        file = parent/relative
        if sha(file) != result["artifacts"][relative]["sha256"]:
            raise ValueError(f"本次任务产物哈希不符：{relative}")
        return file
    coarse_source = native("condition/real_0.txt")
    medium_source = native("s2/generated/sample/Generated/result_0_0.txt")
    if sha(coarse_source) != ARCHIVE["source_condition"]["S1"]:
        raise ValueError("本次条件不是冻结的 000609 S1。")
    s1, s2 = load_sparse(coarse_source,S1), load_sparse(medium_source,S2)
    paths = [native(item["path"]) for item in result["tiles"]]
    tiles = [load_sparse(file,TILE) for file in paths]
    offsets = [item["origin_xy"] for item in result["tiles"]]
    if tuple(map(tuple,offsets)) != OFFSETS:
        raise ValueError("本次任务子块坐标与正式协议不一致。")
    hashes = [sha(file) for file in paths]
    coverage = coverage_count(tiles,offsets,FINE)
    if not np.array_equal(coverage,np.load(native("coverage.npy"),allow_pickle=False)):
        raise ValueError("本次任务覆盖计数不符。")
    with np.load(native("s3-seam-v2/comparison.npz"),allow_pickle=False) as archive:
        road = archive["road"]
        owner = archive["owner"]
    masks = masks_for(owner, coverage)
    arrays = archive_inputs()
    refs, valid = {"S3":arrays["truth"]}, arrays["valid"]
    return s1,s2,refs,valid,tiles,offsets,hashes,coverage,masks,road,sha(medium_source)


def fusion(directory, policy, report, parent=None):
    if parent is None:
        arrays = archive_inputs()
        s1,s2,tiles,road = (arrays[k] for k in ("coarse","medium","tiles","road"))
        refs,valid = {"S3":arrays["truth"]},arrays["valid"]
        offsets = [item["origin_xy"] for item in ARCHIVE["tiles"]]
        hashes = [item["sha256"] for item in ARCHIVE["tiles"]]
        medium_hash = ARCHIVE["source_condition"]["S2"]
        coverage = coverage_count(tiles,offsets,FINE)
        _,owner = replay_center(tiles,offsets)
        masks = masks_for(owner, coverage)
    else:
        s1,s2,refs,valid,tiles,offsets,hashes,coverage,masks,road,medium_hash = current_fusion_inputs(parent)
    expected = PROTOCOL["fusion"]["exact_config"]
    if sha(HERE/"fusion_config.json") != PROTOCOL["fusion"]["sha256"] or policy not in expected["groups"]:
        raise ValueError("正式融合配置或策略校验失败。")
    parent_id = parent.name if parent else None
    dump(directory/"inputs.json", {"sample": SAMPLE, "parent_job":parent_id, "tiles": [{"tile_id": i,
         "origin_xy": offset, "sha256": h} for i,(offset,h) in enumerate(zip(offsets,hashes,strict=True))],
         "S1": ARCHIVE["source_condition"]["S1"], "S2": medium_hash,
         "weights": {k: v["sha256"] for k,v in SETTINGS["weights"].items()},
         "truth": ARCHIVE["references"]["truth"], "valid": ARCHIVE["references"]["valid"],
         "strategy": policy, "parameters": expected["groups"][policy], "variant_config_sha256": PROTOCOL["fusion"]["sha256"],
         "protocol_sha256": ARCHIVE["source_protocol_sha256"]})
    report(f"已校验 S1/S2、九个原生子块、真值和有效掩码；开始计算 {policy}。子块来源 {parent_id or ARCHIVE['source_run_id']}。")
    begin = perf_counter()
    center, owner = replay_center(tiles, offsets)
    base = weighted_vote(tiles, offsets, center)[0] if policy in ("F10", "F11") else center
    coarse = coarse_road_on_fine(s1, FINE)
    candidate = coarse & road
    support = raw_class_support(tiles, offsets, FINE, ROAD) > 0
    allowed = None
    repair_start = perf_counter()
    if policy in ("F01", "F11"):
        output, _, trace = road_constraint(base, tiles, offsets, s1, road, enabled=True)
        allowed, _ = verify_repair(base, output, candidate, trace, support)
    elif policy == "V3-reference":
        output, new_owner, trace = support_repair(center, owner, tiles, road, False)
        verify(output, new_owner, center, tiles)
        allowed, _ = verify_repair(center, output, road, trace, support)
    else:
        output = base
    timing = {"total_ms": (perf_counter()-begin)*1000,
              "repair_ms": (perf_counter()-repair_start)*1000 if allowed is not None else 0}
    result_buffer = io.BytesIO()
    np.save(result_buffer,output,allow_pickle=False)
    match = sha256(result_buffer.getvalue()).hexdigest()==ARCHIVE["frozen_outputs"][policy]
    if parent is None and not match:
        raise ValueError(f"{policy} 与冻结正式输出哈希不一致。")
    unequal = 0 if match else None
    report("已比对完整 NumPy 输出的冻结 SHA-256。" if match else "本次新输出 SHA-256 与冻结结果不同。")
    geometry = PROTOCOL["evaluation"]["geometry"]
    rows, _ = score_case(SAMPLE, policy, output, support, masks, coarse, road, valid, refs["S3"], None, timing)
    changes = quantify_changes(center, output, masks, valid, refs["S3"], candidate, allowed,
                               {"voxel_xyz_m":geometry["fine_xyz_step_m"], "origin_xyz_m":geometry["origin_xyz_m"]})
    np.save(directory/"result.npy", output, allow_pickle=False)
    np.save(directory/"coarse.npy", s1, allow_pickle=False)
    np.save(directory/"medium.npy", s2, allow_pickle=False)
    save_native(directory/"result.txt", output)
    np.save(directory/"coverage.npy", coverage, allow_pickle=False)
    np.save(directory/"changed_vs_F00.npy", center != output, allow_pickle=False)
    gained = masks["G2_seam"][...,None] & valid & (center != ROAD) & (output == ROAD)
    delta = np.zeros(FINE, np.uint8)
    delta[gained & (refs["S3"] == ROAD)] = 1
    delta[gained & (refs["S3"] != ROAD)] = 2
    return {"kind": "fusion", "sample": SAMPLE, "parent_job":parent_id, "policy": policy, "timing": timing,
            "frozen_unequal_voxels":unequal,
            "matching_frozen": match, "metrics": {r["region"]: r for r in rows}, "changes_vs_F00": changes,
            "seam_overlay": {"owner":render_blob(directory,"owner",owner+1),
                             "road_delta":render_blob(directory,"seam-delta",delta)},
            "states": {"S3": render_blob(directory, "S3", output)}}


def collect_refinement(directory, plan, probe, report):
    s2root, s3root = directory/"s2", directory/"s3-seam-v2"
    medium_path = s2root/"generated/sample/Generated/result_0_0.txt"
    metrics = {"S2": read(s2root/"metrics.json"), "S3": read(s3root/"metrics.json")}
    for stage, condition_hash in (("S2", plan["condition_sha256"]), ("S3", sha(medium_path))):
        info = metrics[stage]
        if (info["checkpoint_sha256"] != plan["checkpoints"][stage.lower()] or
                info["condition_sha256"] != condition_hash or info["seed"] != plan["seed"] or
                info["exit_code"] != 0 or info["missing_outputs"] or not info["deterministic_algorithms"]):
            raise ValueError(f"{stage} 的权重、条件或退出状态校验失败。")
    native = s3root/"generated/sample/Generated"
    grids = [load_sparse(native/f"result_0_{i}.txt", TILE) for i in range(9)]
    coverage = coverage_count(grids, OFFSETS, FINE)
    coarse = np.load(directory/"coarse.npy", allow_pickle=False)
    medium = load_sparse(medium_path, S2)
    center, owner = replay_center(grids, OFFSETS)
    if not (coverage > 0).all() or not np.array_equal(center, load_sparse(s3root/"generated/sample/GeneratedFusion/merged_0.txt", FINE)):
        raise ValueError("S3 覆盖或中心融合核验失败。")
    np.save(directory/"coverage.npy", coverage, allow_pickle=False)
    np.save(directory/"result.npy", center, allow_pickle=False)
    np.save(directory/"medium.npy", medium, allow_pickle=False)
    save_native(directory/"result.txt", center)
    states = {stage: render_blob(directory, stage, grid) for stage,grid in (("S1", coarse), ("S2", medium), ("S3", center))}
    report("S2、九块 S3 及中心融合均已收齐；已校验实际阶段条件和覆盖。")
    return {"kind": "refinement", "source":plan["identity"]["source"], "policy": "F00", "states": states, "stage_metrics": metrics,
            "covered_xy": int(np.count_nonzero(coverage)), "gpu": probe,
            "tiles": [{"path": p.relative_to(directory).as_posix(), "sha256": sha(p), "origin_xy": offset}
                      for i,offset in enumerate(OFFSETS) for p in [native/f"result_0_{i}.txt"]]}
