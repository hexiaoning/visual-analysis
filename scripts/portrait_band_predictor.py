"""Trainable 32-to-128 whole-face brightness band predictors."""

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class WholeBand(nn.Module):
    def __init__(self, width=20, context=24, *, outputs=1):
        super().__init__()
        self.start = nn.Conv2d(9, width, 3, padding=1)
        self.local = nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.SiLU(),
                                   nn.Conv2d(width, width, 3, padding=1))
        self.context = nn.Sequential(nn.Conv2d(width, context, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(context, context, 3, padding=2, dilation=2), nn.SiLU())
        self.bands = nn.Conv2d(width + context, outputs * 16, 3, padding=1)

    def forward(self, observed):
        fine = F.silu(self.start(observed))
        fine = F.silu(fine + self.local(fine))
        broad = self.context(F.avg_pool2d(fine, 4))
        broad = F.interpolate(broad, scale_factor=4., mode="bilinear", align_corners=False)
        return F.pixel_shuffle(self.bands(torch.cat((fine, broad), dim=1)), 4)


class ResidualBand(WholeBand):
    """Start at the interpolated observation and learn signed texture corrections."""

    def __init__(self):
        super().__init__(32, 32)
        nn.init.zeros_(self.bands.weight)
        nn.init.zeros_(self.bands.bias)
        self.register_buffer("to_gray", torch.tensor([.114, .587, .299]).reshape(1, 3, 1, 1))
        kernel = torch.from_numpy(cv2.getGaussianKernel(21, 2.5).astype(np.float32))
        self.register_buffer("gaussian", kernel.reshape(1, 1, 21, 1))

    def forward(self, observed):
        neutral = (observed[:, :3] + observed[:, 3:6]) * .5
        gray = (neutral * self.to_gray).sum(dim=1, keepdim=True)
        gray = F.interpolate(gray, scale_factor=4., mode="bicubic", align_corners=False)
        horizontal = F.conv2d(F.pad(gray, (10, 10, 0, 0), mode="reflect"), self.gaussian.transpose(-2, -1))
        low = F.conv2d(F.pad(horizontal, (0, 0, 10, 10), mode="reflect"), self.gaussian)
        return gray - low + super().forward(observed)


class BandHypotheses(WholeBand):
    """Condition distinct regional residual modes on the same observation."""

    def __init__(self, templates):
        prototypes = torch.as_tensor(templates, dtype=torch.float32)
        if prototypes.ndim != 3 or prototypes.shape[1:] != (128, 128) or len(prototypes) < 2:
            raise ValueError("Expected at least two 128px residual templates")
        super().__init__(24, 28, outputs=len(prototypes))
        self.register_buffer("templates", prototypes[None].clone())
        nn.init.zeros_(self.bands.weight)
        nn.init.zeros_(self.bands.bias)

    def forward(self, observed):
        return self.templates + super().forward(observed)
