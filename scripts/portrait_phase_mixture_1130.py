"""Decode coherent hypotheses for the unmeasured first moment of each strip."""
import torch
from torch import nn
import torch.nn.functional as F

from portrait_band_network_1129 import correction


def axis(x):
    return torch.linspace(-1., 1., 16, device=x.device, dtype=x.dtype)


def moment(x):
    """Horizontal signed contrast of each four-by-sixteen sensor cell."""
    if x.ndim != 4 or x.shape[1] != 1 or x.size(-1) % 16 or x.size(-2) % 4:
        raise ValueError('expected full sensor cells')
    v = x.reshape(*x.shape[:2], x.size(-2)//4, 4, x.size(-1)//16, 16)
    return ((v-v.mean((3, 5), keepdim=True))*axis(x)).mean((3, 5))


def constrain(x, low, slope):
    """Project real-valued predictions onto both constraints."""
    y = correction(x, low)
    v = axis(x)
    delta = (slope-moment(y))/v.square().mean()
    return y+(delta[..., None]*v).flatten(-2).repeat_interleave(4, -2)


class MomentDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(8, 48, 3, padding=1), nn.SiLU(),
                                      nn.Conv2d(48, 48, 3, padding=1), nn.SiLU(),
                                      nn.Conv2d(48, 48, 3, padding=1), nn.SiLU(),
                                      nn.Conv2d(48, 64, 3, padding=1))

    def forward(self, low, slope):
        if (low.shape != slope.shape or low.ndim != 4 or low.shape[1] != 1
                or min(low.shape[-2:]) < 2):
            raise ValueError('incompatible moments')
        def neighbors(z):
            p = F.pad(z, (1, 1, 1, 1), mode='replicate')
            return [p[:, :, 1:-1, :-2]-z, p[:, :, 1:-1, 2:]-z,
                    p[:, :, :-2, 1:-1]-z, p[:, :, 2:, 1:-1]-z]
        data = torch.cat([(low-128.)/64., slope/8.,
                          *neighbors(low/32.), *neighbors(slope/8.)[2:]], 1)
        b, _, h, w = low.shape
        residual = self.features(data).reshape(b, 4, 16, h, w)
        residual = residual.permute(0, 3, 1, 4, 2).reshape(b, 1, h*4, w*16)
        x = F.interpolate(low, scale_factor=(4, 16), mode='bicubic', align_corners=False)
        return constrain(x+16.*residual, low, slope)


def possibilities(model, low, base):
    """Generate signed alternatives relative to the inferred central moment."""
    if low.shape != (1, 1, 128, 32) or base.shape != (1, 1, 512, 512):
        raise ValueError('expected an aligned face')
    center = moment(base)
    # A horizontal shift changes the first moment according to the local curvature.
    z = F.pad(low, (1, 1, 0, 0), mode='replicate')
    curvature = z[..., :-2]+z[..., 2:]-2.*low
    y = torch.arange(128, device=low.device, dtype=low.dtype)[:, None]*4.+1.5
    x = torch.arange(32, device=low.device, dtype=low.dtype)*16.+7.5
    face = torch.exp(-.5*(((x-256.)/127.)**6+((y-298.)/115.)**6))
    change = 8.*torch.tanh(curvature/95.)*face
    horizontal = torch.tanh((x-256.)/25.)
    vertical = torch.tanh((300.-y)/28.)
    outputs = [center]
    for field in (horizontal*vertical, horizontal, vertical):
        outputs.extend([center-change*field, center+change*field])
    slopes = torch.cat(outputs)
    return model(low.expand(len(outputs), -1, -1, -1), slopes)

class ContrastDistribution(nn.Module):
    """Estimate the conditional first moment and scale from nearby sensor cells."""
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(5, 32, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(32, 2, 1))

    def forward(self, low):
        if low.ndim != 4 or low.shape[1] != 1 or min(low.shape[-2:]) < 2:
            raise ValueError('invalid strip observation')
        p = F.pad(low, (1, 1, 1, 1), mode='replicate')
        dx = (p[:, :, 1:-1, 2:]-p[:, :, 1:-1, :-2])/2.
        dy = (p[:, :, 2:, 1:-1]-p[:, :, :-2, 1:-1])/2.
        xx = p[:, :, 1:-1, 2:]+p[:, :, 1:-1, :-2]-2.*low
        yy = p[:, :, 2:, 1:-1]+p[:, :, :-2, 1:-1]-2.*low
        inputs = torch.cat([(low-128.)/64., dx/16., dy/8., xx/32., yy/16.], 1)
        shift, width = self.body(inputs).chunk(2, 1)
        return dx*(17./96.)+4.*shift, .2+F.softplus(width)*3.


def likelihood(mean, width, target):
    return (torch.log(width)+.5*((mean-target)/width).square()).mean()


def draws(model, low, mean, width):
    """Correlate conditional deviations over facial regions, not isolated pixels."""
    if (low.shape != (1, 1, 128, 32) or mean.shape != low.shape
            or width.shape != low.shape or not torch.isfinite(width).all() or (width <= 0).any()):
        raise ValueError('invalid conditional scales')
    y = torch.arange(128, device=low.device, dtype=low.dtype)[:, None]*4.+1.5
    x = torch.arange(32, device=low.device, dtype=low.dtype)*16.+7.5
    envelope = torch.exp(-.5*(((x-256.)/126.)**6+((y-294.)/119.)**6))
    side = torch.tanh((x-256.)/25.)
    top = torch.tanh((302.-y)/30.)
    p = F.pad(low, (1, 1, 0, 0), mode='replicate')
    sense = torch.tanh((p[..., :-2]+p[..., 2:]-2.*low)/24.)
    z = [mean]
    for direction in (side*top*sense, side*sense, top*sense):
        change = envelope*direction*width
        z.extend([mean-change, mean+change])
    return model(low.expand(7, -1, -1, -1), torch.cat(z))