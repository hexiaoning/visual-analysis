"""Paired synthetic shutter calibration for single-image motion sets."""
import torch
from torch.nn import functional as F


def expose(sharp, fields, drift):
    """Apply several exposure strengths to one reference, with identical drift."""
    if sharp.shape[1:] != (1, 128, 128) or fields.shape != (len(sharp), 4, 3, 32, 32):
        raise ValueError("expected matching 128px patches and four fields")
    if drift.shape != (len(sharp), 2):
        raise ValueError("expected one global motion per patch")
    n = len(sharp)
    y, x = torch.meshgrid(torch.arange(128, device=sharp.device),
                          torch.arange(128, device=sharp.device), indexing="ij")
    grid = torch.stack((x, y), -1).to(sharp.dtype)
    v = F.interpolate(fields.flatten(0, 1), size=128, mode="bilinear",
                      align_corners=False).reshape(n, 4, 3, 128, 128)
    times = sharp.new_tensor([-1., -1/3, 1/3, 1.])
    offset = times[None, :, None]*drift[:, None]
    points = grid+offset[:, :, None, None]+2*v[:, :, :2].permute(0, 1, 3, 4, 2)
    values = F.grid_sample(sharp, ((points+.5)/64-1).reshape(n, 512, 128, 2),
                           padding_mode="border", align_corners=False)
    return (values.reshape(n, 4, 128, 128)+12*v[:, :, 2]).clamp(0, 255).mean(1, keepdim=True)


def amplitude(x):
    local = x[..., 12:25, 8:24]
    return (local.square().mean((1, 3, 4))+.001).sqrt()


def paired_loss(pred, truth, count):
    """Penalize incorrect absolute excursions and weak/strong differences."""
    if not 0 < 2*count <= len(pred) or pred.shape != truth.shape:
        raise ValueError("missing paired samples")
    err = torch.log(amplitude(pred)+.05)-torch.log(amplitude(truth)+.05)
    return err.abs().mean()+(err[:count]-err[count:2*count]).abs().mean()