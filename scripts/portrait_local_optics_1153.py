"""Estimate local image formation and correct only the measurable frequency bands."""
import cv2
import numpy as np
from portrait_preimage import BlockMeanCamera


def gray(x):
    return cv2.cvtColor(x,cv2.COLOR_BGR2GRAY).astype('f')


def solve(observation, prior):
    """Return two regularized solutions and a blur map using overlapping cosine windows."""
    if (prior.shape!=(512,512,3) or prior.dtype!=np.uint8 or
            observation.dtype!=np.uint8 or observation.shape not in ((512,512,3),(32,32,3))):
        raise ValueError('expected a 512px prior and BGR8 observation')
    small = len(observation)==32
    cam = BlockMeanCamera(16)
    if small:
        # Adjoint of the block sampler applied to the residual. Work around
        # the prior, never treat the interpolated thumbnail as actual detail.
        target = np.repeat(np.repeat(gray(observation)-gray(cam.forward(prior)),16,0),16,1)
    else:
        target = gray(observation)
    ref = gray(prior)
    n = 128
    u = np.sin(np.pi*(np.arange(n)+.5)/n)
    window = np.outer(u,u).astype('f')
    f = np.fft.fftfreq(n)
    r2 = (f[:,None]**2+f[None,:n//2+1]**2).astype('f')
    levels = np.array([.8,1.5,2.2,3.,4.,5.5,7.5,10.],dtype='f')
    transfer = np.exp(-2*np.pi**2*r2*levels[:,None,None]**2)
    band = (r2>.025**2)&(r2<.145**2)
    integrator = (np.sinc(16*f[:,None])*np.sinc(16*f[None,:n//2+1])).astype('f')
    integrator[r2>1/32**2]=0
    ys = np.pad(target,64,mode='reflect')
    ps = np.pad(ref,64,mode='reflect')
    maps = np.zeros((3,640,640),'f')
    for i in range(0,513,64):
        for j in range(0,513,64):
            roi = np.s_[i:i+n,j:j+n]
            a,b = ys[roi],ps[roi]
            if small:
                residual = np.fft.rfft2(a*window)
                h = integrator
                maps[2][roi] += 16*window**2
            else:
                p = np.fft.rfft2((b-b.mean())*window)
                y = np.fft.rfft2((a-a.mean())*window)
                # Match band powers independent of phase shifts in the generative prior.
                power = np.abs(p[band])**2
                measured = np.sum(np.abs(y[band])**2)
                expected = (transfer[:,band]**2*power).sum(1)
                floor = 2.*(window**2).sum()*band.sum()
                k = np.argmin(abs(np.log((expected+floor)/(measured+1))))
                h = transfer[k]
                residual = y-h*p+(a.mean()-b.mean())*np.fft.rfft2(window)
                maps[2][roi] += levels[k]*window**2
            for k,reg in enumerate((.06,.009)):
                gain = h/(h*h+reg*(1+120*r2))
                correction = np.fft.irfft2(residual*gain,s=(n,n))
                maps[k][roi] += window*correction
    maps = maps[:,64:-64,64:-64]
    result = []
    for delta in (np.zeros_like(ref),*maps[:2]):
        pic = np.uint8(np.clip(np.rint(prior+delta[...,None]),0,255))
        result.append(cam.project_smooth(observation,pic) if small else pic)
    return np.stack(result),maps[2]


def screen_guard(clean, base, candidate):
    """Limit corrections to locally corroborated structure, keeping the prior exposure."""
    if any(x.shape!=(512,512,3) or x.dtype!=np.uint8 for x in (clean,base,candidate)):
        raise ValueError('expected aligned 512px BGR8')
    def blur(x,s):
        return cv2.GaussianBlur(x,(0,0),s)
    def gradient(x):
        a = blur(gray(x),3.)
        return np.stack([cv2.Sobel(a,-1,j,1-j,scale=.125) for j in (0,1)],2)
    a,b = gradient(clean),gradient(base)
    def dot(x,y):
        return blur((x*y).sum(2),5.)
    support = dot(a,b)/np.sqrt((1+dot(a,a))*(1+dot(b,b)))
    mask = np.clip((support-.48)/.42,0,1)
    change = gray(candidate)-gray(base)
    change = blur(change,1.65)-blur(change,8.)
    # Reject residual texture without a corresponding edge in the prior.
    edge = np.sqrt(dot(b,b))
    weight = mask*np.clip((edge-.65)/2.5,0,1)
    delta = weight*12*np.tanh(change/12)
    return np.uint8((base+delta[...,None]).round().clip(0,255))


def edge_variants(pic):
    """Vary texture strength while preserving the mid-scale outline of each feature."""
    if pic.shape!=(512,512,3) or pic.dtype!=np.uint8:
        raise ValueError("expected aligned BGR8")
    y = gray(pic)
    mid = cv2.GaussianBlur(y,(0,0),1.1)
    fine = y-mid
    edge = mid-cv2.GaussianBlur(y,(0,0),2.3)
    # Avoid reinforcing fine oscillations which disagree with the broader edge.
    def avg(a):
        return cv2.GaussianBlur(a,(0,0),3.)
    coherence = np.clip(avg(edge*fine)/np.sqrt((avg(edge**2)+2)*(avg(fine**2)+.5)),0,1)
    variants = []
    for gain in (-.7,.6,1.25):
        change = gain*fine if gain<0 else gain*(.45+coherence)*fine
        variants.append(np.uint8((pic+np.clip(change,-24,24)[...,None]).round().clip(0,255)))
    return np.stack(variants)