"""Research model for a pair of real exposure endpoints from a single frame."""
import torch
from torch import nn
from torch.nn import functional as F


class PairNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Conv2d(16,32,3,padding=1)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Conv2d(32,32,3,padding=k,dilation=k),nn.SiLU(),
                          nn.Conv2d(32,32,3,padding=1))
            for k in (1,2,1)])
        self.out = nn.Conv2d(32,32,3,padding=1)

    def forward(self,x):
        # Space-to-depth keeps sensor phase, including the finest observed details.
        z = self.input(F.pixel_unshuffle(x,4))
        for block in self.blocks:
            z = z + block(z)
        return x + F.pixel_shuffle(self.out(z),4)


def loss_pair(predicted, target):
    """One ordering for the whole patch, including shared intermediate frames."""
    if predicted.shape[1] != 2 or target.shape[1] != 4:
        raise ValueError("expected two predictions and four time samples")
    def parts(x):
        low = F.avg_pool2d(x,5,1,2,count_include_pad=False)
        return torch.cat((x, 2*(x-low)),dim=2)
    p,q = parts(predicted),parts(target)
    def cost(t):
        end = (p-t[:,::3]).abs().mean((1,2,3))
        inner = ((2*p+p.flip(1))/3-t[:,1:3]).abs().mean((1,2,3))
        return end+.35*inner
    amplitude = ((p[:,0]-p[:,1]).abs()-(q[:,0]-q[:,3]).abs()).abs().mean()
    return torch.minimum(cost(q),cost(q.flip(1))).mean()+.12*amplitude


def energy_loss(predicted, target):
    """Match local gradient strength and excursion of the two endpoints."""
    y = target[:,::3]
    def pool(x):
        return F.avg_pool2d(x,12,12)
    def magnitude(x):
        return (pool(x.square())+1.e-5).sqrt()
    def energy(x):
        levels = [x]+[F.avg_pool2d(x,k,1,k//2,count_include_pad=False)
                      for k in (3,7,15)]
        return torch.stack([magnitude(a-b) for a,b in zip(levels,levels[1:])],dim=2)
    p,q = energy(predicted),energy(y)
    # Symmetric penalties do not choose a time direction from a single crop.
    detail = (p.mean(1)-q.mean(1)).abs().mean()
    def motion(x):
        return magnitude(x[:,1:]-x[:,:1])
    spread = (motion(predicted)-motion(y)).abs().mean()
    return 1.8*detail+.45*spread