#!/usr/bin/env python3
"""Pure utilities shared by the SemCity local-editing experiments."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

GRID_SHAPE = (256, 256, 32)
FORMAL_MASK_SHAPE = (32, 20, 32)
FORMAL_SEEDS = (0, 1, 2)
BOUNDARY_BAND_XY = 5


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_label(path: Path) -> np.ndarray:
    values = np.fromfile(path, dtype=np.uint16)
    if values.size != int(np.prod(GRID_SHAPE)):
        raise ValueError(f"{path}: expected {np.prod(GRID_SHAPE)} uint16 values, got {values.size}")
    return values.reshape(GRID_SHAPE)


def unpack_invalid(path: Path) -> np.ndarray:
    compressed = np.fromfile(path, dtype=np.uint8)
    expected = int(np.prod(GRID_SHAPE)) // 8
    if compressed.size != expected:
        raise ValueError(f"{path}: expected {expected} bytes, got {compressed.size}")
    bits = np.unpackbits(compressed, bitorder="big")
    return bits.reshape(GRID_SHAPE).astype(bool)


def learning_lut(yaml_path: Path) -> np.ndarray:
    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    mapping = {int(key): int(value) for key, value in config["learning_map"].items()}
    lut = np.zeros(max(mapping) + 1, dtype=np.uint16)
    for raw_id, learning_id in mapping.items():
        lut[raw_id] = learning_id
    return lut


def to_learning(raw: np.ndarray, lut: np.ndarray) -> np.ndarray:
    semantic = np.asarray(raw, dtype=np.uint32) & 0xFFFF
    if semantic.size and int(semantic.max()) >= len(lut):
        raise ValueError(f"raw semantic id {int(semantic.max())} exceeds learning LUT")
    return lut[semantic]


def validate_bounds(bounds: list[list[int]] | tuple[tuple[int, int], ...],
                    *, require_even_xy: bool = True,
                    require_formal_shape: bool = False) -> tuple[tuple[int, int], ...]:
    if len(bounds) != 3 or any(len(pair) != 2 for pair in bounds):
        raise ValueError("mask_half_open_xyz must contain three [start,end] pairs")
    normalized = tuple((int(pair[0]), int(pair[1])) for pair in bounds)
    for axis, ((start, end), size) in enumerate(zip(normalized, GRID_SHAPE)):
        if not 0 <= start < end <= size:
            raise ValueError(f"axis {axis}: invalid half-open bounds [{start},{end}) for size {size}")
    if normalized[2] != (0, GRID_SHAPE[2]):
        raise ValueError("SemCity triplane RePaint currently requires the mask to span z=[0,32)")
    if require_even_xy and any(value % 2 for pair in normalized[:2] for value in pair):
        raise ValueError("formal x/y mask bounds must be even for 2x triplane alignment")
    shape = tuple(end - start for start, end in normalized)
    if require_formal_shape and shape != FORMAL_MASK_SHAPE:
        raise ValueError(f"formal mask shape must be {FORMAL_MASK_SHAPE}, got {shape}")
    return normalized


def make_mask(bounds: tuple[tuple[int, int], ...]) -> np.ndarray:
    mask = np.zeros(GRID_SHAPE, dtype=bool)
    (x0, x1), (y0, y1), (z0, z1) = bounds
    mask[x0:x1, y0:y1, z0:z1] = True
    return mask


def restore_protected(result: np.ndarray, condition: np.ndarray,
                      mask: np.ndarray) -> tuple[np.ndarray, int]:
    if result.shape != GRID_SHAPE or condition.shape != GRID_SHAPE or mask.shape != GRID_SHAPE:
        raise ValueError("condition, result and mask must all use the 256x256x32 xyz grid")
    changed_before = int(np.count_nonzero((result != condition) & ~mask))
    restored = result.copy()
    restored[~mask] = condition[~mask]
    return restored, changed_before


def mask_rings(mask: np.ndarray, width: int = BOUNDARY_BAND_XY) -> tuple[np.ndarray, np.ndarray]:
    """Return inside/outside x-y rings while preserving the full z extent."""
    if width < 1:
        raise ValueError("ring width must be positive")
    footprint = mask.any(axis=2)
    inside = np.zeros_like(footprint)
    outside = np.zeros_like(footprint)
    xs, ys = np.where(footprint)
    if not len(xs):
        return np.zeros_like(mask), np.zeros_like(mask)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    inside[x0:min(x0 + width, x1), y0:y1] = True
    inside[max(x1 - width, x0):x1, y0:y1] = True
    inside[x0:x1, y0:min(y0 + width, y1)] = True
    inside[x0:x1, max(y1 - width, y0):y1] = True
    outside[max(0, x0 - width):x0, max(0, y0 - width):min(GRID_SHAPE[1], y1 + width)] = True
    outside[x1:min(GRID_SHAPE[0], x1 + width), max(0, y0 - width):min(GRID_SHAPE[1], y1 + width)] = True
    outside[max(0, x0 - width):min(GRID_SHAPE[0], x1 + width), max(0, y0 - width):y0] = True
    outside[max(0, x0 - width):min(GRID_SHAPE[0], x1 + width), y1:min(GRID_SHAPE[1], y1 + width)] = True
    return np.repeat(inside[:, :, None], GRID_SHAPE[2], axis=2), np.repeat(outside[:, :, None], GRID_SHAPE[2], axis=2)
