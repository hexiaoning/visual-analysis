"""Research-only shared observation to four exchangeable subpixel reconstructions."""
import itertools
import torch
from torch import nn
from torch.nn import functional as F


class SetDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3,48,3,padding=1), nn.LeakyReLU(.15),
            nn.Conv2d(48,48,3,padding=1), nn.LeakyReLU(.15),
            nn.Conv2d(48,48,3,padding=1), nn.LeakyReLU(.15),
            nn.Conv2d(48,128,3,padding=1), nn.PixelShuffle(2), nn.LeakyReLU(.15),
            nn.Conv2d(32,64,3,padding=1), nn.PixelShuffle(2), nn.LeakyReLU(.15),
            nn.Conv2d(16,16,3,padding=1), nn.PixelShuffle(2))

    def forward(self,x):
        if x.ndim!=4 or x.shape[1]!=1:
            raise ValueError('expected a single luminance channel')
        base = F.interpolate(x,scale_factor=8,mode='bicubic',align_corners=False)
        pad = F.pad(x,(2,2,2,2),mode='replicate')
        high = x-F.avg_pool2d(pad,5,1)
        norm = (F.avg_pool2d(F.pad(high.square(),(2,2,2,2),mode='replicate'),5,1)+.04).sqrt()
        residual = self.layers(torch.cat([high/norm,high,norm],1))
        pred = base+residual*F.interpolate(norm,scale_factor=8,mode='bilinear',align_corners=False)
        return correct(pred,x)


def correct(pred,obs):
    for _ in range(2):
        err = obs-F.avg_pool2d(pred,8,8)
        pred = pred+F.interpolate(err,scale_factor=8,mode='bicubic',align_corners=False)
    return pred


def assign(pred,truth):
    """Exact minimum-cost one-to-one assignment per entire training crop."""
    if pred.shape!=truth.shape or pred.ndim!=4 or pred.shape[1]!=4:
        raise ValueError('four hypotheses and references required')
    with torch.no_grad():
        a,b = [z.flatten(2) for z in (pred,truth)]
        sim = a@b.transpose(1,2)
        perms = torch.tensor(list(itertools.permutations(range(4))),device=pred.device)
        scores = sim[:,torch.arange(4,device=pred.device),perms].sum(-1)
        ids = perms[scores.argmax(1)]
    return truth[torch.arange(len(pred),device=pred.device)[:,None],ids]


def objective(pred,truth):
    a,b = [t[:,:,12:-12,12:-12] for t in (pred,truth)]
    b = assign(a,b)
    delta = a-b
    pixel = (delta.square()+.0001).sqrt().mean()
    grad = sum(delta.diff(dim=k).abs().mean() for k in (2,3))
    # A common edge map cannot account for variations between exposures.
    def spread(t):
        return t.std(1,correction=0)
    return pixel+.7*grad+.35*(spread(a)-spread(b)).abs().mean()


def local_objective(pred,truth):
    """Match smaller regions one-to-one and penalize under-dispersed edge profiles."""
    def parts(x):
        n,c,h,w=x.shape
        if h%2 or w%2:
            raise ValueError('expected even dimensions')
        return x.reshape(n,c,2,h//2,2,w//2).permute(0,2,4,1,3,5).reshape(-1,c,h//2,w//2)
    a,b=parts(pred[:,:,8:-8,8:-8]),parts(truth[:,:,8:-8,8:-8])
    b=assign(a,b)
    error=a-b
    edge=sum(error.diff(dim=k).abs().mean() for k in (2,3))
    spread=(a.std(1,correction=0)-b.std(1,correction=0)).abs().mean()
    def energy(x):
        fine=x-F.avg_pool2d(x,3,1,1,count_include_pad=False)
        return (F.avg_pool2d(fine.square(),8,8)+1.e-6).sqrt()
    return error.abs().mean()+edge+1.3*spread+1.5*(energy(a)-energy(b)).abs().mean()