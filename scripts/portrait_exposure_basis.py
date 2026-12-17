"""Train on aligned long exposures and four real short exposures per observation."""
import torch
from torch import nn
import torch.nn.functional as F


class ExposureNet(nn.Module):
    """Predict a shared correction and three zero-mean temporal basis fields."""
    def __init__(self):
        super().__init__()
        self.entry = nn.Sequential(nn.Conv2d(4, 16, 3, padding=1), nn.LeakyReLU(.1),
                                   nn.Conv2d(16, 16, 3, padding=1), nn.LeakyReLU(.1))
        self.down = nn.Conv2d(16, 24, 4, stride=2, padding=1)
        self.wide = nn.Conv2d(24, 32, 4, stride=2, padding=1)
        self.blocks = nn.ModuleList(nn.Conv2d(32, 32, 3, padding=i, dilation=i) for i in (1, 2, 3, 1))
        self.up = nn.Conv2d(56, 24, 3, padding=1)
        self.mix = nn.Sequential(nn.Conv2d(40, 24, 3, padding=1), nn.LeakyReLU(.1),
                                 nn.Conv2d(24, 4, 3, padding=1))
        nn.init.zeros_(self.mix[-1].bias)

    def forward(self, image):
        def average(n):
            return F.avg_pool2d(image, n, 1, n//2, count_include_pad=False)

        def expand(x):
            return F.interpolate(x, scale_factor=2., mode='bilinear', align_corners=False)

        coarse = average(9)
        z = torch.cat(((image-.5), 8.*(image-average(3)), 4.*(image-coarse),
                       2.*(image-coarse).abs()), 1)
        fine = self.entry(z)
        half = F.leaky_relu(self.down(fine), .1)
        x = F.leaky_relu(self.wide(half), .1)
        for layer in self.blocks:
            x = x+.45*F.leaky_relu(layer(x), .1)
        up = F.leaky_relu(self.up(torch.cat((half, expand(x)), 1)), .1)
        center, slope, curve, odd = (.32*self.mix(torch.cat((expand(up), fine), 1)).tanh()).chunk(4, 1)
        base = image+center
        return torch.cat((base+curve-slope, base-curve-slope/3.-odd,
                          base-curve+slope/3.+odd, base+curve+slope), 1).clamp(0., 1.)


def objective(pred, truth, source):
    """Allow global time reversal but never reverse isolated eyes, lips or pixels."""
    def cost(x):
        return x.abs().mean((1, 2, 3))

    def edge(x):
        return x-F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)

    def error(target):
        delta = pred-target
        temporal = delta[:, 1:]-delta[:, :-1]
        return cost(delta)+1.2*cost(edge(delta))+.35*cost(temporal)

    reconstruction = torch.minimum(error(truth), error(truth.flip(1)))
    span = lambda x: x.amax(1, keepdim=True)-x.amin(1, keepdim=True)
    spread = cost(span(pred)-span(truth))
    contrast = cost(F.avg_pool2d(edge(pred).abs()-edge(truth).abs(), 8).mean(1, keepdim=True))
    replay = cost(pred.mean(1, keepdim=True)-source)
    return (reconstruction+.31*spread+.64*contrast+.18*replay).mean()
