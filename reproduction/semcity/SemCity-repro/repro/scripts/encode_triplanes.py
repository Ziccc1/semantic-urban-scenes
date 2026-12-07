#!/usr/bin/env python3
"""Encode one deterministic shard of all 19,945 SemanticKITTI triplanes."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from common import ROOT, configure_paths, require_cuda, require_locked_root, sha256, write_json


class Entries(Dataset):
    def __init__(self, entries): self.entries = entries
    def __len__(self): return len(self.entries)
    def __getitem__(self, index):
        dataset, dataset_index = self.entries[index]
        return dataset[dataset_index]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        parser.error("invalid shard index/count")
    require_locked_root(); require_cuda(); configure_paths(args.data_root, args.checkpoint)
    sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
    from dataset.kitti_dataset import SemKITTI
    from diffusion.triplane_util import compose_featmaps
    from encoding.networks import AutoEncoderGroupSkip
    namespace = argparse.Namespace(geo_feat_channels=16, feat_channel_up=64,
        mlp_hidden_channels=128, mlp_hidden_layers=4, z_down=False, padding_mode="replicate",
        lovasz=True, dataset="kitti", triplane=True, pos=True, voxel_fea=False,
        num_class=20, data_path=str(args.data_root.resolve()),
        yaml_path=str(ROOT / "dataset/semantic-kitti.yaml"))
    datasets = [SemKITTI(namespace, split, get_query=False, folder="voxels") for split in ("train", "val")]
    all_entries = sorted(((path, dataset, i) for dataset in datasets for i, path in enumerate(dataset.im_idx)),
                         key=lambda item: item[0])
    if len(all_entries) != 19945: raise RuntimeError(f"Expected 19,945 entries, got {len(all_entries)}")
    assigned = [(dataset, i) for ordinal, (_, dataset, i) in enumerate(all_entries)
                if ordinal % args.num_shards == args.shard_index]
    loader = DataLoader(Entries(assigned), batch_size=1, shuffle=False, num_workers=args.workers,
                        pin_memory=True, persistent_workers=args.workers > 0)
    model = AutoEncoderGroupSkip(namespace).cuda().eval()
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint["model"], strict=True)
    written = skipped = 0; started = time.time()
    with torch.no_grad():
        for vox, _, _, _, paths, invalid in loader:
            source = Path(paths[0]); target = args.data_root / source.parent.parent.name / "triplane" / f"{source.stem}.npy"
            if target.is_file() and not args.overwrite: skipped += 1; continue
            vox = vox.long().cuda(non_blocking=True); invalid = invalid.bool().cuda(non_blocking=True); vox[invalid] = 0
            planes = model.encode(vox)
            combined, _ = compose_featmaps(*(plane.squeeze(0) for plane in planes), (128, 128, 32))
            array = combined.detach().cpu().numpy()
            if not np.isfinite(array).all(): raise RuntimeError(f"non-finite triplane: {source}")
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_suffix(f".npy.tmp-{os.getpid()}")
            with temp.open("wb") as handle: np.save(handle, array)
            temp.replace(target); written += 1
    write_json(args.report, {"shard_index": args.shard_index, "num_shards": args.num_shards,
        "eligible_total": len(all_entries), "assigned": len(assigned), "written": written,
        "skipped": skipped, "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256(args.checkpoint), "elapsed_seconds": time.time() - started})
    return 0


if __name__ == "__main__": raise SystemExit(main())

