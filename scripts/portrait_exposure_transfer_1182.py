"""Research model for cross-video shutter compensation and conditional face hypotheses."""
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def features(frame):
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[-1] != 3:
        raise ValueError("expected BGR8")
    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY).astype('f')
    bands = [(gray-cv2.GaussianBlur(gray,(0,0),s))/k for s,k in ((1,4),(3,10),(8,20))]
    return np.dstack([(frame.astype('f')-100)/80,*bands]).transpose(2,0,1).copy()


def network():
    layers = []
    for i,d in enumerate((1,1,2,3,2,1)):
        layers.extend([nn.Conv2d(16 if i else 6,16,3,dilation=d,padding=d),
                       nn.LeakyReLU(.15)])
    layers.append(nn.Conv2d(16,5,3,padding=1))
    return nn.Sequential(*layers)


def objective(pred, truth):
    """Exposure and midpoint regression, then patchwise bidirectional coverage."""
    if pred.shape[1]!=5 or truth.shape!=(len(pred),8,*pred.shape[2:]):
        raise ValueError("invalid hypothesis or reference batch")
    p,t = [x[:,:,10:-10,10:-10] for x in (pred,truth)]
    point = (p[:,:2]-t[:,[0,4]]).abs().mean((0,2,3))
    def distance(x,y):
        return (x[:,:,None]-y[:,None,1:]).abs().mean((-2,-1))
    a = p[:,2:]
    cost = distance(a,t)
    for dim in (-1,-2):
        cost = cost+.45*distance(torch.diff(a,dim=dim),torch.diff(t,dim=dim))
    return 2*point[0]+point[1]+cost.amin(1).mean()+.35*cost.amin(2).mean()


@torch.inference_mode()
def predict(model,frame):
    """Return corrected exposure, central estimate and three hypothesis planes."""
    x = torch.from_numpy(features(frame))[None]
    z = model(F.pad(x,(12,)*4,mode='reflect'))[0,:,12:-12,12:-12]
    if not torch.isfinite(z).all():
        raise ValueError("nonfinite prediction")
    pics = frame.astype('f')[None]+z.cpu().numpy()[...,None]*10
    return np.clip(np.rint(pics),0,255).astype('uint8')


def contour_spread(pred, truth):
    """Match spatial detail and between-frame contour dispersion on local cells."""
    p,t = pred[:,2:,10:-10,10:-10],truth[:,1:,10:-10,10:-10]
    def descriptor(q):
        # Discard spatially uniform brightness shifts between alternatives.
        h = q-F.avg_pool2d(q,5,1,2,count_include_pad=False)
        rms = lambda x: (x.square().mean(1,keepdim=True)+1.e-4).sqrt()
        return F.avg_pool2d(torch.cat([rms(h),rms(h-h.mean(1,keepdim=True))],1),4)
    return (descriptor(p)-descriptor(t)).abs().mean()