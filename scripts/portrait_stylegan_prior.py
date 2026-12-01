"""Sample the official NVIDIA StyleGAN2 FFHQ 512 network on CPU.

Supply a trusted NVlabs/stylegan3 source checkout (tested commit
c233a919a6faee6e36a316ddd4eddababad1adf9) and NVIDIA NGC's version 1
stylegan2-ffhq-512x512.pkl. The checksum below pins that exact binary.
Code and model are loaded locally. The caller controls PyTorch's CPU threads.
"""

from collections.abc import Iterable, Iterator
from hashlib import sha256
import importlib
from numbers import Integral, Real
from pathlib import Path
import sys

import numpy as np


STYLEGAN_WEIGHTS_SHA256 = "d2b1c92f41ce8a64c55f7a75ef06c4c0eef9e17b1eb29aae8c10fb37b3e60478"
OFFICIAL_WEIGHTS_URL = "https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan2/versions/1/files/stylegan2-ffhq-512x512.pkl"


def _load_generator(source: Path, weights: Path):
    source = source.resolve()
    for relative in ("legacy.py", "torch_utils/persistence.py", "dnnlib/__init__.py"):
        if not (source / relative).is_file():
            raise ValueError(f"Missing {relative} in the NVlabs/stylegan3 source directory")
    # The NVIDIA loader and pickle use absolute Python imports. Reusing another
    # checkout's project modules would silently mix two implementations.
    for name in ("legacy", "dnnlib", "torch_utils"):
        module = sys.modules.get(name)
        if module is not None and not Path(getattr(module, "__file__", "") or "").resolve().is_relative_to(source):
            raise ValueError(f"Already loaded {name} outside the requested NVIDIA source directory")
    with weights.open("rb") as handle:
        digest = sha256()
        for chunk in iter(lambda: handle.read(2**20), b""):
            digest.update(chunk)
        if digest.hexdigest() != STYLEGAN_WEIGHTS_SHA256:
            raise ValueError("Unexpected SHA-256 for the official StyleGAN2 FFHQ 512 checkpoint")
        handle.seek(0)
        sys.path.insert(0, str(source))
        try:
            loader = importlib.import_module("legacy")
            model = loader.load_network_pkl(handle)["G_ema"].eval().requires_grad_(False).cpu()
        finally:
            sys.path.remove(str(source))
    if model.c_dim != 0 or model.img_resolution != 512:
        raise ValueError("Expected the unconditional 512px FFHQ generator")
    return model


def _latent(seed, dimension):
    return np.random.RandomState(seed).randn(1, dimension).astype(np.float32)


def _decoded_bgr(rgb, label):
    import torch

    if rgb.shape != (1, 3, 512, 512) or not torch.isfinite(rgb).all():
        raise ValueError(f"Invalid StyleGAN2 output for {label}")
    pixels = (rgb[0].permute(1, 2, 0) * 127.5 + 128).clamp(0, 255).to(torch.uint8).numpy()
    return np.ascontiguousarray(pixels[:, :, ::-1])


def synthesis_prefix(synthesis, styles, resolution, **block_options):
    """Return the feature and skip-RGB planes after a StyleGAN2 block.

    Preserve the synthesis network's shared ToRGB and next-block style index.
    The partial RGB image can differ from a downsample of the complete output.
    """
    if resolution not in synthesis.block_resolutions:
        raise ValueError("Resolution is not a synthesis block")
    if len(styles.shape) != 3 or styles.shape[2] != synthesis.w_dim:
        raise ValueError("Expected batched synthesis styles")
    feature = image = None
    offset = 0
    for side in synthesis.block_resolutions:
        block = getattr(synthesis, f"b{side}")
        end = offset + block.num_conv + block.num_torgb
        if end > styles.shape[1]:
            raise ValueError("Not enough styles for the requested synthesis block")
        feature, image = block(feature, image, styles[:, offset:end], **block_options)
        if side == resolution:
            return feature, image
        offset += block.num_conv
    raise ValueError("Resolution is not a synthesis block")


def generate_stylegan_faces(source: Path, weights: Path, first_seed: int, count: int) -> Iterator[tuple[int, np.ndarray]]:
    """Yield (seed, contiguous BGR uint8 image) using fixed noise and truncation 0.75."""
    if any(isinstance(n, bool) or not isinstance(n, Integral) for n in (first_seed, count)):
        raise ValueError("first_seed and count must be integers")
    first_seed, count = int(first_seed), int(count)
    if not 0 <= first_seed < 2**32 or count < 0 or first_seed + count > 2**32:
        raise ValueError("Requested seeds must be in [0, 2**32) and count must be nonnegative")
    if count == 0:
        return
    import torch

    model = _load_generator(Path(source), Path(weights))
    labels = torch.zeros((1, 0))
    for seed in range(first_seed, first_seed + count):
        with torch.inference_mode():
            z = _latent(seed, model.z_dim)
            rgb = model(torch.from_numpy(z), labels, truncation_psi=.75, noise_mode="const", force_fp32=True)
            bgr = _decoded_bgr(rgb, f"seed {seed}")
        yield seed, bgr


def generate_stylegan_mixes(source: Path, weights: Path, mixes: Iterable[tuple[int, int, int]], *,
                            strength: float = 1.) -> Iterator[tuple[tuple[int, int, int], np.ndarray]]:
    """Render each (early seed, late seed, split index) with the same fixed noise.

    The split is in synthesis style inputs, with 0 and num_ws yielding the
    pure late and early seeds respectively at full strength. Intermediate
    strength interpolates the early styles and leaves the suffix unchanged.
    Truncation matches the pure bank.
    """
    if isinstance(strength, bool) or not isinstance(strength, Real) or not 0 <= strength <= 1:
        raise ValueError("Mix strength must be in [0, 1]")
    strength = float(strength)
    import torch

    model = _load_generator(Path(source), Path(weights))
    labels = torch.zeros((1, 0))
    for early, late, split in mixes:
        if any(isinstance(n, bool) or not isinstance(n, Integral) or not 0 <= n < 2**32 for n in (early, late)):
            raise ValueError("Style seeds must be in [0, 2**32)")
        if isinstance(split, bool) or not isinstance(split, Integral) or not 0 <= split <= model.num_ws:
            raise ValueError(f"Style split must be in [0, {model.num_ws}]")
        key = int(early), int(late), int(split)
        with torch.inference_mode():
            late_style = model.mapping(torch.from_numpy(_latent(late, model.z_dim)), labels, truncation_psi=.75)
            if split and strength and early != late:
                early_style = model.mapping(torch.from_numpy(_latent(early, model.z_dim)), labels, truncation_psi=.75)
                prefix = early_style[:, :split]
                late_style[:, :split] = prefix if strength == 1. else late_style[:, :split].lerp(prefix, strength)
            rgb = model.synthesis(late_style, noise_mode="const", force_fp32=True)
            bgr = _decoded_bgr(rgb, f"mix {key}")
        yield key, bgr
