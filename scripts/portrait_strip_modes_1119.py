"""Research-only conditional strip detail model. No images or dataset paths in inference."""
import torch
from torch import nn
import torch.nn.functional as F


class StripModes(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(5,48,3,padding=1),nn.LeakyReLU(.1),
                                  nn.Conv2d(48,48,3,padding=1),nn.LeakyReLU(.1),
                                  nn.Conv2d(48,48,3,padding=1),nn.LeakyReLU(.1),
                                  nn.Conv2d(48,5*64,1))

    def forward(self,low):
        b,_,h,w = low.shape
        x = F.pad(low,(1,1,1,1),mode='replicate')
        diff = [(x[:,:,1+i:1+i+h,1+j:1+j+w]-low)/32. for i,j in ((0,-1),(0,1),(-1,0),(1,0))]
        features = torch.cat([(low-127.5)/80.,*diff],1)
        d = self.body(features).view(b,5,4,16,h,w)
        d = d-d.mean((2,3),keepdim=True)
        return (
            low[:,:,None,None]+16.*d).permute(0,1,4,2,5,3).reshape(b,5,h*4,w*16)


def objective(pred,truth,competition):
    def blocks(x):
        return F.avg_pool2d(x,(16,32),stride=(16,32))
    # A common head estimates the conditional center. Other heads compete
    # over whole edge neighborhoods rather than independently per pixel.
    err = (pred-truth)/16.
    fine = err-F.avg_pool2d(err,3,1,1,count_include_pad=False)
    mid = err-F.avg_pool2d(err,7,1,3,count_include_pad=False)
    loss = blocks(err.abs()+fine.abs()*1.4+mid.abs()*.6)
    others = loss[:,1:]
    return (loss[:,0].mean()+others.mean()*(1.-competition)
            +others.min(1).values.mean()*competition)


def detail_loss(pred,truth):
    """Balance normalized band agreement and absolute contrast on the source patches."""
    def blur(x,k):
        return F.avg_pool2d(x,k,1,k//2,count_include_pad=False)
    def cells(x):
        return F.avg_pool2d(x,(16,32))
    def compare(a,b):
        combined = cells(a*a)+cells(b*b)
        correlation = (2*cells(a*b)+1.)/(combined+1.)
        delta = torch.log1p(cells(a*a))-torch.log1p(cells(b*b))
        return 1.-correlation+.055*delta.abs()
    x = torch.cat([pred,truth],1)
    smooth = blur(x,3)
    fine = x-smooth
    middle = smooth-blur(x,7)
    d = compare(fine[:,:-1],fine[:,-1:])+compare(middle[:,:-1],middle[:,-1:])
    loss = d+cells((pred-truth).abs())/36.
    return loss[:,0].mean()+.85*loss[:,1:].min(1).values.mean()+.15*loss[:,1:].mean()