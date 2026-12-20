"""Post-hoc reference-density check. Never replaces the two official score files."""
import argparse
import csv
import hashlib
import io
import json
from importlib.metadata import version
from pathlib import Path

import torch
from PIL import Image
from torch_fidelity.datasets import ImagesPathDataset
from torch_fidelity.utils import create_feature_extractor

from inventory import HERE, check


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()
    results = HERE / 'results'
    ledger = results / 'images-4071.csv'
    with ledger.open(newline='') as f:
        entries = list(csv.DictReader(f))
    check(version('torch-fidelity') == '0.4.0' and len(entries) == 8142, 'protocol')
    device = 'cpu' if args.cpu else 'cuda'
    torch.backends.cudnn.allow_tf32 = False
    net = create_feature_extractor('vgg16', ['fc2_relu'], cuda=not args.cpu)

    class Verified(ImagesPathDataset):
        def __getitem__(self, i):
            row = entries[i]
            data = (args.root / row['png']).read_bytes()
            check(hashlib.sha256(data).hexdigest() == row['png_sha256'], row['png'])
            with Image.open(io.BytesIO(data)) as im:
                return self.transforms(im.convert('RGB'))

    paths = [r['png'] for r in entries]
    check(paths == [f'{side}/{i:06d}.png' for side in ('generated', 'real')
                    for i in range(4071)], 'ordering')
    loader = torch.utils.data.DataLoader(Verified(paths), batch_size=16, num_workers=6,
                                         shuffle=False, prefetch_factor=1)
    batches = []
    for i, pixels in enumerate(loader):
        batches.append(net(pixels.to(device))[0].cpu())
        if i % 50 == 0:
            print(i, '/', len(loader), flush=True)
    gen, real = torch.cat(batches).double().split(4071)
    # Independently reconstruct the union of 3-NN balls in double precision.
    gg, rr, gr = torch.cdist(gen, gen), torch.cdist(real, real), torch.cdist(gen, real)
    gg.fill_diagonal_(float('inf'))
    rr.fill_diagonal_(float('inf'))
    audit = dict(images_sha256=hashlib.sha256(ledger.read_bytes()).hexdigest(),
                 feature_device=device, feature='vgg16/fc2_relu', batch=16,
                 distance='cpu/float64', k=3, references=[], comparisons=[])
    for stride in (5, 1):
        distances, neighbors = rr[::stride, ::stride].topk(3, largest=False)
        radii = distances[:, -1]
        gaps = (neighbors - torch.arange(len(radii))[:, None]).abs() * stride
        audit['references'].append(dict(stride=stride, count=len(radii),
            median_radius=radii.median().item(), neighbors_within_3_frames=int((gaps <= 3).sum()),
            total_neighbors=gaps.numel()))
        for n in (815, 4071):
            gen_radii = gg[:n, :n].kthvalue(3).values
            d = gr[:n, ::stride]
            p = int((d <= radii).any(dim=1).sum())
            r = int((d.T <= gen_radii).any(dim=1).sum())
            audit['comparisons'].append(dict(generated=n, real=len(radii),
                precision_hits=p, recall_hits=r, precision=p/n, recall=r/len(radii)))
    print(audit)
    (results / 'precision-audit.json').write_text(json.dumps(audit, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
