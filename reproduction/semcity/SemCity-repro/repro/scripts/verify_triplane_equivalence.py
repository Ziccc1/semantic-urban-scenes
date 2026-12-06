#!/usr/bin/env python3
"""Compare cached triplanes with fresh online AE encoding."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

from common import ROOT, configure_paths, require_cuda, require_locked_root, sha256, write_json


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require_locked_root()
    require_cuda()
    configure_paths(args.data_root, args.checkpoint)
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))

    from dataset.kitti_dataset import SemKITTI
    from diffusion.triplane_util import compose_featmaps
    from encoding.networks import AutoEncoderGroupSkip

    namespace = argparse.Namespace(
        geo_feat_channels=16, feat_channel_up=64, mlp_hidden_channels=128,
        mlp_hidden_layers=4, z_down=False, padding_mode="replicate", lovasz=True,
        dataset="kitti", triplane=True, pos=True, voxel_fea=False, num_class=20,
        data_path=str(args.data_root.resolve()), yaml_path=str(ROOT / "dataset/semantic-kitti.yaml"),
    )
    model = AutoEncoderGroupSkip(namespace).cuda().eval()
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint["model"], strict=True)
    records = []
    with torch.no_grad():
        for split in ("train", "val"):
            dataset = SemKITTI(namespace, split, get_query=False, folder="voxels")
            for index in sorted({0, len(dataset) // 2, len(dataset) - 1}):
                vox, _, _, _, source, invalid = dataset[index]
                vox = torch.as_tensor(vox, dtype=torch.long).unsqueeze(0).cuda()
                invalid = torch.as_tensor(invalid, dtype=torch.bool).unsqueeze(0).cuda()
                vox[invalid] = 0
                planes = model.encode(vox)
                online, _ = compose_featmaps(*(plane.squeeze(0) for plane in planes), (128, 128, 32))
                source = Path(source)
                cached_path = args.data_root / source.parent.parent.name / "triplane" / f"{source.stem}.npy"
                cached = np.load(cached_path)
                fresh = online.cpu().numpy()
                maximum_error = float(np.max(np.abs(cached - fresh)))
                if cached.shape != (16, 160, 160) or not np.array_equal(cached, fresh):
                    raise RuntimeError(f"Online/cache mismatch at {source}: max abs error {maximum_error}")
                records.append({"split": split, "dataset_index": index, "source": str(source),
                                "cache": str(cached_path), "maximum_absolute_error": maximum_error})
    write_json(args.output, {
        "schema_version": 1,
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256(args.checkpoint),
        "comparisons": records,
        "all_exact": True,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
