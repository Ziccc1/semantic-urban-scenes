"""Generate one PrITTI layout from the released DiT-B pipeline."""

import argparse
import json
import os
from pathlib import Path
import time

from diffusers import DDPMScheduler, DiTTransformer2DModel
import torch

from pritti.autoencoder.modeling.models.lvae.lvae_config import LVAEConfig
os.environ.setdefault("PRITTI_CACHE_ROOT", str(Path.cwd() / "cache"))
from pritti.autoencoder.modeling.models.lvae.lvae_wrapper import LVAEDecoderWrapper
from pritti.diffusion.modeling.ldm_pipeline import LDMPipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--denormalize", action="store_true")
    parser.add_argument("--inpaint", action="store_true", help="Test a center mask on the generated layout.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(0)
    torch.cuda.reset_peak_memory_stats()
    pipeline = LDMPipeline(
        decoder=LVAEDecoderWrapper.from_pretrained(
            args.checkpoint / "decoder", local_files_only=True
        ),
        transformer=DiTTransformer2DModel.from_pretrained(
            args.checkpoint / "transformer", local_files_only=True
        ),
        scheduler=DDPMScheduler.from_pretrained(
            args.checkpoint / "scheduler", local_files_only=True
        ),
    ).to("cuda")
    torch.cuda.synchronize()
    start = time.perf_counter()
    captured = {}

    def capture_latent(module, inputs):
        captured["latent"] = inputs[0].detach()

    # The upstream decode method calls decoder.forward directly, so capture
    # its input at the decode boundary.
    if args.inpaint:
        original_decode = pipeline.decoder.decode

        def decode(latent):
            capture_latent(pipeline.decoder, (latent,))
            return original_decode(latent)

        pipeline.decoder.decode = decode
    rasters, vectors = pipeline(
        class_labels=[0],
        num_classes=3,
        num_inference_timesteps=args.steps,
        guidance_scale=4.0,
    )
    torch.cuda.synchronize()
    raster = rasters[0].torch_to_numpy(apply_sigmoid=True)
    vector = vectors[0].torch_to_numpy(apply_sigmoid=True)
    if args.denormalize:
        raster = raster.denormalize(denormalize_minmax=True)
        vector = vector.denormalize(LVAEConfig())
    torch.save({"raster": raster, "vector": vector}, args.output / "layout.pt")
    if args.inpaint:
        pipeline.decoder.decode = original_decode
        latent = captured["latent"]
        mask = torch.ones_like(latent)
        height, width = mask.shape[-2:]
        mask[..., height // 4 : 3 * height // 4, width // 4 : 3 * width // 4] = 0
        repaired, repaired_rasters, repaired_vectors = pipeline.inpaint(
            gt_labels=[0],
            gt_masks=mask,
            gt_latents=latent,
            scheduler_config=pipeline.scheduler.config,
            num_inference_timesteps=args.steps,
            jump_length=10,
            jump_n_sample=1,
            generator=torch.Generator(device="cuda").manual_seed(1),
        )
        delta = (repaired[0] - latent[0]).abs()
        torch.save(
            {
                "raster": repaired_rasters[0].torch_to_numpy(apply_sigmoid=True),
                "vector": repaired_vectors[0].torch_to_numpy(apply_sigmoid=True),
                "keep_mask": mask.cpu().bool(),
                "edited_latent_max_delta": delta[mask[0] == 0].max().item(),
                "kept_latent_max_delta": delta[mask[0] == 1].max().item(),
            },
            args.output / "inpainted_layout.pt",
        )
        torch.cuda.synchronize()
    summary = {
        "seed": 0,
        "class_label": 0,
        "steps": args.steps,
        "denormalized": args.denormalize,
        "inpainted": args.inpaint,
        "seconds": time.perf_counter() - start,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
