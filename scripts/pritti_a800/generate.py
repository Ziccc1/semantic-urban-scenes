"""PrITTI DiT-B / serial, resumable, 250 steps, guidance 1, one GPU."""
import csv
import gc
import gzip
import zlib
import hashlib
import json
import os
import random
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = Path(os.environ.get("PRITTI_EXP_ROOT", ROOT / "results"))
N = 50000
LABELS = ("low", "medium", "high")
NAMES = ("ground_raster", "objects_vector")


def put(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def candidate(base, i):
    return base / LABELS[i % 3] / str(i)


def signatures(folder):
    result = []
    for name in NAMES:
        data = (folder / (name + ".gz")).read_bytes()
        if not gzip.decompress(data):
            raise ValueError(folder)
        result.append(hashlib.sha256(data).hexdigest())
    return result


def complete(base, start, end):
    marker = base / "batches" / f"{start:05d}.json"
    if not marker.is_file():
        return False
    try:
        data = json.loads(marker.read_text())
        return data["start"] == start and data["end"] == end and data["hashes"] == [
            signatures(candidate(base/"samples_cache", i)) for i in range(start, end)]
    except (EOFError, zlib.error, OSError, ValueError, KeyError, TypeError):
        return False


def assign(base, batch, size):
    if batch < 3 or batch % 3:
        raise ValueError("Batch must be a positive multiple of three")
    base.mkdir(parents=True, exist_ok=True)
    (base/"batches").mkdir(exist_ok=True)
    run = dict(batch=batch, size=size, seed_policy="torch+numpy+python: batch start ID",
               steps=250, guidance=1.0, model="ldm_b",
               version=hashlib.sha256((ROOT/"SHA256SUMS").read_bytes()).hexdigest())
    spec = base/"protocol.json"
    if spec.exists() and json.loads(spec.read_text()) != run:
        raise RuntimeError("Existing protocol differs. Do not mix batch sizes or models.")
    put(spec, run)


def generate(cfg):
    import torch
    import numpy as np
    from pritti.diffusion.experiments import samples_caching as sc
    if tuple(sc.MAP_ID_TO_RANGE_STR[i] for i in range(3)) != LABELS:
        raise RuntimeError("Vegetation label order changed")
    accelerator = sc.build_accelerator(cfg)
    pipe = sc.build_pipeline_from_checkpoint(cfg).to("cuda")
    if hasattr(pipe, "set_progress_bar_config"):
        pipe.set_progress_bar_config(disable=True)
    store = sc.FeatureCachePickle()
    vae = sc.LVAEConfig()
    price = float(os.environ.get("RATE", "8"))
    device = torch.cuda.get_device_name()
    print(device, torch.__version__, "CNY/hour", price, flush=True)

    @torch.no_grad()
    def draw(base, start, end, batch, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = time.monotonic()
        labels = list(range(3)) * (batch//3)
        rasters, vectors = pipe(class_labels=labels, num_inference_timesteps=250,
                                guidance_scale=1.0, num_classes=3)
        if not len(rasters) == len(vectors) == batch:
            raise RuntimeError("Unexpected model output length")
        hashes = []
        for n in range(end-start):
            dest = candidate(base/"samples_cache", start+n)
            dest.mkdir(parents=True, exist_ok=True)
            r = rasters[n].torch_to_numpy(apply_sigmoid=True).denormalize(denormalize_minmax=True)
            v = vectors[n].torch_to_numpy(apply_sigmoid=True).denormalize(vae)
            for name, feature in zip(NAMES, (r,v)):
                store.store_computed_feature_to_folder(dest/name, feature)
            hashes.append(signatures(dest))
        torch.cuda.synchronize()
        elapsed = time.monotonic()-before
        peak = torch.cuda.max_memory_allocated()/2**30
        info = dict(start=start, end=end, seed=seed, seconds=elapsed, peak_GiB=peak,
                    gpu=device, batch=batch, hashes=hashes)
        put(base/"batches"/f"{start:05d}.json", info)
        print(f"{base.name}: {end} saved | {elapsed:.2f}s | {peak:.2f} GiB", flush=True)
        return elapsed, peak

    mode = os.environ["MODE"]
    if mode == "bench":
        (OUT/"benchmark.json").unlink(missing_ok=True)
        base = OUT/"tests"/time.strftime("%Y%m%d-%H%M%S")
        base.mkdir(parents=True, exist_ok=False)
        assign(base/"warmup",3,3)
        draw(base/"warmup",0,3,3,1000000)
        results = []
        for batch in (6,12,24,48,96):
            sub = base/f"b{batch}"
            assign(sub,batch,batch)
            try:
                elapsed, peak = draw(sub,0,batch,batch,1000000+batch)
            except torch.cuda.OutOfMemoryError:
                print("OOM at",batch,"using earlier successful results")
                break
            finally:
                gc.collect()
                torch.cuda.empty_cache()
            hours = elapsed / batch * N / 3600
            result = dict(batch=batch, seconds_per_sample=round(elapsed/batch,4),
                          peak_GiB=round(peak,2), hours=round(hours,2), yuan=round(hours*price,2))
            results.append(result)
            put(base/"timings.json",results)
            print(result,flush=True)
        if not results:
            raise RuntimeError("No successful timing run")
        best = min(results,key=lambda r:r["seconds_per_sample"])
        put(OUT/"benchmark.json",dict(gpu=device,rate=price,runs=results,best=best))
        print("Estimate only, full run NOT started:",best)
        return

    batch = int(os.environ["BATCH"])
    base = OUT/"full"
    assign(base,batch,N)
    for start in range(0,N,batch):
        end = min(N,start+batch)
        if complete(base,start,end):
            continue
        if (OUT/"PAUSE").exists():
            print("Paused before",start)
            return
        draw(base,start,end,batch,start)
    validate(base,N)


def validate(base,size):
    spec=json.loads((base/"protocol.json").read_text())
    batch=spec["batch"]
    if spec["size"]!=size:
        raise ValueError("wrong pool size")
    if sum(1 for p in (base/"samples_cache").glob("*/*") if p.is_dir()) != size:
        raise ValueError("unexpected sample count")
    with (base/"manifest.tmp").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["id","class","seed","raster_sha256","vector_sha256"])
        for start in range(0,size,batch):
            end=min(start+batch,size)
            if not complete(base,start,end):
                raise ValueError(f"Bad or missing batch at {start}")
            meta=json.loads((base/"batches"/f"{start:05d}.json").read_text())
            for i,pair in enumerate(meta["hashes"],start):
                writer.writerow([i,LABELS[i%3],meta["seed"],*pair])
    (base/"manifest.tmp").replace(base/"manifest.csv")
    print("Validated",size,"file pairs")


if __name__ == "__main__":
    if os.environ["MODE"]=="verify":
        validate(OUT/"full",N)
    else:
        from pritti.script import run_diffusion
        run_diffusion.run_samples_caching = generate
        run_diffusion.main()
