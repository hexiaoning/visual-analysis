"""Estimate conditional appearance corrections for an optical portrait inverse."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import cv2
from scipy.fft import rfft2, irfft2

if __package__:
    from .portrait_conditional_bands import bands
else:
    from portrait_conditional_bands import bands


def cues(raw, base, anchor, kernel):
    light, color = bands(raw, base, anchor, kernel)
    channels = light + color
    channels = channels[..., :12] + channels[..., 12:]
    # Physical reconstruction terms and progressively less observable detail.
    selected = channels[..., (0, 2, 4, 6, 7, 8, 9, 10)]
    return np.ascontiguousarray((selected * 24.).reshape(*anchor.shape[:2], 24), dtype=np.float32)


class LocalRefiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(24, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=2, dilation=2), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, 6, 3, padding=1))
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x):
        y = self.layers(x)
        return y[:, :3], y[:, 3:]


def paired_loss(outputs, targets, *, local=True):
    """Use ordered target arrays but allow either polarity for their difference."""
    # Estimate a central solution and a signed displacement under the two orderings.
    center, offset = outputs
    first, second = targets
    def robust(error):
        def norm(x):
            return (x.square()+.0036).sqrt().mean((1, 2, 3))
        return norm(error) + .25*(norm(torch.diff(error, dim=2)) + norm(torch.diff(error, dim=3)))
    def joint(a,b):
        l = robust(a-first)
        r = robust(b-second)
        return .4*(l+r)+.2*torch.maximum(l, r)
    a, b = center-offset, center+offset
    original = (.65*torch.minimum(joint(a,b), joint(b,a)) + .35*robust(center-.5*(first+second))).mean()
    if not local:
        return original
    # Per-patch sign-free matching keeps spatial variation instead of forcing
    # one global polarity for unrelated regions of the face.
    target = .5 * (second-first)
    def pool(field):
        return F.avg_pool2d(field, 5, stride=3)
    def energy(field):
        return (pool(field.square()) + .0036).sqrt()
    rms = (energy(target) - energy(offset)).abs().mean()
    scale = (energy(target.mean(1,keepdim=True)) - energy(offset.mean(1,keepdim=True))).abs().mean()
    plus = pool((target-offset).square().mean(1,keepdim=True))
    minus = pool((target+offset).square().mean(1,keepdim=True))
    matching = (torch.minimum(plus,minus)+.0036).sqrt().mean()
    return original + .5*matching + .65*rms + .3*scale


def align_unordered(fields, sigma=2.0, iterations=3):
    """Combine K half-differences. Swapping either output changes no local pair."""
    x = np.asarray(fields, dtype=np.float32)
    if (x.ndim != 4 or x.shape[-1] != 3 or min(x.shape) < 1
            or not np.isfinite(x).all() or not np.isfinite(sigma)
            or sigma <= 0 or not isinstance(iterations, int) or iterations < 1):
        raise ValueError("Invalid ensemble")
    def smooth(field):
        return cv2.GaussianBlur(field, (0, 0), sigma)
    power = np.stack([smooth((v*v).mean(axis=-1)) for v in x])
    current = x[int(power.mean(axis=(1, 2)).argmax())]
    fallback = np.take_along_axis(x, power.argmax(axis=0)[None, ..., None], axis=0)[0]
    for _ in range(iterations):
        overlap = np.stack([smooth((current*v).mean(axis=-1)) for v in x])
        agreement = overlap / np.sqrt(power+1.e-12)
        total = np.sum(agreement[..., None]*x, axis=0)
        mass = np.sum(np.abs(agreement), axis=0)
        # At orthogonal patches choose a real prediction instead of zero.
        current = np.where(mass[..., None]>1.e-8, total/np.maximum(mass[..., None], 1.e-8), fallback)
    return current


def align(features, network):
    """Undo the eight square symmetries on each predicted field."""
    # The last two dimensions are image coordinates. Keep the channels fixed.
    if (features.ndim != 3 or features.shape[0] != features.shape[1]
            or min(features.shape) < 1 or not np.isfinite(features).all()):
        raise ValueError("Expected a square grid of feature vectors")
    x = torch.from_numpy(np.ascontiguousarray(features)).permute(2,0,1)
    def forward(z,i):
        r=torch.rot90(z,i%4,(-2,-1))
        return r if i<4 else r.flip(-1)
    def backward(z,i):
        return torch.rot90(z if i<4 else z.flip(-1),-(i%4),(-2,-1))
    batch = torch.stack([forward(x,i) for i in range(8)]).contiguous(memory_format=torch.channels_last)
    with torch.inference_mode():
        outputs=network(batch)
        if len(outputs) != 2 or any(plane.shape != (8, 3, *features.shape[:2]) for plane in outputs):
            raise ValueError("Expected two aligned 3-channel predictions per view")
        return tuple(torch.stack([backward(row,i) for i,row in enumerate(plane)]).permute(0,2,3,1).cpu().numpy() for plane in outputs)


def hidden(delta,kernel,ridge=.004):
    """Attenuate variation in well-observed spatial frequencies before raster certification."""
    if (delta.ndim != 3 or min(delta.shape[:2]) < 2 or delta.shape[-1] != 3
            or not np.isfinite(delta).all() or not np.isfinite(ridge) or ridge <= 0.
            or kernel.ndim != 2 or not np.isfinite(kernel).all() or np.min(kernel) < 0.
            or abs(kernel.sum()-1.) > 1.e-4 or any(k%2 != 1 or k > 2*n-2
                                                  for k, n in zip(kernel.shape, delta.shape[:2]))):
        raise ValueError("Invalid optical residual")
    h,w=delta.shape[:2]
    plane=np.zeros((2*h-2,2*w-2),dtype=np.float32)
    a,b=kernel.shape
    plane[:a,:b]=kernel
    strength=np.abs(rfft2(np.roll(plane,(-(a//2),-(b//2)),axis=(0,1))))**2
    x=np.pad(delta,((0,h-2),(0,w-2),(0,0)),mode='reflect')
    y=irfft2(rfft2(x,axes=(0,1))*(ridge/(strength+ridge))[...,None],s=plane.shape,axes=(0,1))
    # The approximation is only exact for an axis-symmetric PSF.
    return y[:h,:w]


def predict(network, raw, base, anchor, kernel, sparse_correction, original_correction,
            *, paired=False, slope=.95):
    """Generate proposals only. Keep the same camera and verify final RGB8 pixels separately.

    Input arrays are normalized HWC. The first result is a center, optionally
    followed by two alternatives. No clear reference is used for inference.
    """
    design = cues(raw, base, anchor, kernel)
    changes, offsets = align(design, network)
    center = anchor + changes.mean(axis=0)/32.
    if not np.isfinite(center).all():
        raise ArithmeticError("Nonfinite learned center")
    correction = sparse_correction(center)
    if (correction.shape != raw.shape or not np.isfinite(correction).all()
            or original_correction.shape != raw.shape or not np.isfinite(original_correction).all()):
        raise ValueError("Invalid optical correction")
    middle = center + .75*correction
    if not paired:
        return (middle,)
    displacement = align_unordered(offsets)/32.
    if not np.isfinite(slope):
        raise ValueError("Nonfinite endpoint slope")
    direction = hidden(displacement, kernel, .008) + slope*original_correction
    return middle, middle-direction, middle+direction
