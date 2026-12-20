"""Write a metric-space repair back into the ground half of a PrITTI latent."""
import numpy as np
import torch
import torch.nn.functional as F

from abc_step import check_roads


def encode_ground(encoder, raster, latent):
    features = raster.normalize().to_feature_tensor().add_dimension().to_device(latent.device)
    return encoder(features).chunk(2, dim=1)[0][0].to(latent)


def ground_region(added, latent, halo):
    height, width = latent.shape[-2:]
    rows, cols = added.shape
    if rows % height or cols % width:
        raise ValueError("Road raster and latent dimensions do not align")
    pixels = torch.from_numpy(added).to(device=latent.device)[None, None].float()
    region = F.max_pool2d(pixels, (rows // height, cols // width))
    if halo:
        region = F.max_pool2d(region, 2 * halo + 1, stride=1, padding=halo)
    # Only the existing forward half is part of the next +X condition.
    region[..., height // 2:, :] = 0
    return region[0].bool()


def decode_ground(decoder, latent):
    return decoder(latent[None]).unpack()[0].torch_to_numpy().denormalize(denormalize_minmax=True)


@torch.no_grad()
def write_back(encoder, decoder, latent, previous_road, original, repaired, buildings,
               diagnostics=False):
    added = np.isfinite(repaired.road.data) & ~np.isfinite(original.road.data)
    target_count = int(added.sum())
    if not target_count:
        return latent, None, {"accepted": False, "reason": "no_added_road", "attempts": []}

    ground, objects = latent.chunk(2)
    reference = check_roads(previous_road, original.road.data)[0]
    original_road = np.isfinite(original.road.data)
    attempts = []

    def verify(candidate, name, region):
        trial = decode_ground(decoder, candidate)
        road = np.isfinite(trial.road.data)
        seam = check_roads(previous_road, trial.road.data)[0]
        preserved = added & road & (np.abs(trial.road.data - repaired.road.data) <= .25)
        height = seam["road_height_p95_m"]
        baseline = reference["road_height_p95_m"]
        spill = int(np.count_nonzero((road & ~original_road) & buildings))
        original_side_changes = int(np.count_nonzero((road != original_road)[road.shape[0] // 2:]))
        record = {"method": name, "target_cells": target_count, "retained_cells": int(preserved.sum()),
                  "retention": float(preserved.sum() / target_count), "seam": seam,
                  "new_building_overlap": spill, "decoded_original_side_changes": original_side_changes,
                  "object_latent_unchanged": torch.equal(candidate[ground.shape[0]:], objects),
                  "protected_latent_unchanged": torch.equal(candidate[:ground.shape[0], ~region[0]],
                                                           ground[:, ~region[0]])}
        record["accepted"] = (
            record["retention"] >= .8 and seam["missing_columns"] < reference["missing_columns"]
            and height is not None and (baseline is None or height <= baseline + .05) and spill == 0
            and record["protected_latent_unchanged"] and record["object_latent_unchanged"]
        )
        attempts.append(record)
        return trial, record

    mu = encode_ground(encoder, original, latent)
    delta = encode_ground(encoder, repaired, latent) - mu
    report = {"accepted": False, "attempts": attempts}
    if diagnostics:
        roundtrip = decode_ground(decoder, torch.cat((mu, objects)))
        report["unedited_roundtrip"] = check_roads(previous_road, roundtrip.road.data)[0]
        report["unedited_roundtrip_changed_road"] = int(
            np.count_nonzero(np.isfinite(roundtrip.road.data) != original_road))
    for halo in (1, 2):
        region = ground_region(added, latent, halo)
        candidate = torch.cat((torch.where(region, ground + delta, ground), objects))
        trial, record = verify(candidate, f"encoded_delta_{halo}", region)
        if record["accepted"]:
            return candidate, trial, {**report, "accepted": True, "selected": record["method"]}

    candidate = fit_edit(decoder, latent, original, repaired, added, buildings, region, candidate)
    trial, record = verify(candidate, "latent_fit_32", region)
    if record["accepted"]:
        return candidate, trial, {**report, "accepted": True, "selected": record["method"]}
    return latent, trial, {**report, "reason": "feedback_gate_rejected"}


def fit_edit(decoder, latent, original, repaired, added, buildings, region, initial):
    ground, objects = latent.chunk(2)
    added_pixels = torch.as_tensor(added, device=latent.device)
    target_z = torch.as_tensor(repaired.normalize().road.data[added], device=latent.device)
    neighborhood = F.max_pool2d(added_pixels[None, None].float(), 17, stride=1, padding=8)[0, 0].bool()
    preserved = neighborhood & ~added_pixels
    old_mask = torch.as_tensor(original.road.mask[preserved.cpu().numpy()], device=latent.device).float()
    blocked = torch.as_tensor(buildings & ~np.isfinite(original.road.data), device=latent.device)
    with torch.enable_grad():
        values = initial[:ground.shape[0]].detach().clone().requires_grad_(True)
        optimizer = torch.optim.Adam([values], lr=.035)
        for _ in range(32):
            optimizer.zero_grad()
            packed = torch.cat((torch.where(region, values, ground), objects))
            road = decoder(packed[None]).road
            logits = road.mask[0]
            added_loss = F.softplus(logits[added_pixels] + 2).mean()
            preserved_loss = F.binary_cross_entropy_with_logits(logits[preserved], old_mask)
            height_loss = F.l1_loss(road.data[0][added_pixels], target_z)
            loss = added_loss + 2 * preserved_loss + 12 * height_loss + .02 * (values - ground).square().mean()
            if blocked.any():
                # Penalize the most road-like invalid cells; averaging over the entire
                # building footprint would hide a few unsafe decoded additions.
                worst = logits[blocked].topk(min(int(blocked.sum()), 12), largest=False).values
                loss += 10 * F.softplus(2 - worst).mean()
            values.grad = torch.autograd.grad(loss, values)[0]
            optimizer.step()
    return torch.cat((torch.where(region, values.detach(), ground), objects))
