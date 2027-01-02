"""Learn a single-image correction from separate simulated screen captures."""
import numpy as np
import cv2
from portrait_carrier_1203 import remove_grid,smooth,byte,ROI

def signal(raw, *, cast_limit=1.45):
    x,peaks=remove_grid(raw)
    y=cv2.cvtColor(x,cv2.COLOR_BGR2GRAY)
    med=np.median(x[ROI],axis=(0,1))
    red=med[2]>cast_limit*max(12.,med[1])
    if red:
        y=(np.maximum(y,0)/255)**.75*315
    return y,red,len(peaks)

def features(y):
    p=smooth(y,1.)
    q=smooth(y,2.4)
    base=smooth(y,6.)
    mag=cv2.magnitude(cv2.Sobel(q,-1,1,0),cv2.Sobel(q,-1,0,1))
    strength=np.sqrt(smooth((q-base)**2,5.)+.5)
    # Use center-symmetric pairs at different distances, high and medium frequencies.
    items=[y-p,p-q,q-base,mag*.125]
    for plane in (y-p,p-q,q-base):
        for d in (1,2,3,5,8):
            for u,v in ((0,d),(d,0),(d,d),(d,-d)):
                items.append(.5*(np.roll(plane,(u,v),(0,1))+np.roll(plane,(-u,-v),(0,1))))
    return items,strength

def design(y,indices):
    items,strength=features(y)
    x=np.stack([a[indices]for a in items],-1)
    s=strength[indices]
    return np.concatenate([x,x/np.maximum(s[...,None],1.)],-1)

def observations(raw,ref):
    y,_,_=signal(raw)
    loc=np.s_[160:420:3,110:404:3]
    x=design(y,loc)
    q=cv2.cvtColor(ref,cv2.COLOR_BGR2GRAY).astype('f')
    bands=np.stack([q-smooth(q,1.),smooth(q,1.)-smooth(q,2.5),smooth(q,2.5)-smooth(q,6.)],-1)
    return x.reshape(-1,x.shape[-1]),bands[loc].reshape(-1,3)

def fit(x,t):
    scale=np.sqrt(np.mean(x*x,axis=0)+.04)
    a=(x/scale).astype('d')
    return (np.linalg.solve(a.T@a+len(a)*.003*np.eye(a.shape[1]),a.T@t)/scale[:,None]).astype('f')

def predict(y,weights):
    loc=np.s_[92:460,50:462]
    a=design(y,loc)
    result=np.zeros((512,512,3),'f')
    result[loc]=a@weights
    return result


def correct(raw, prior, weights):
    """Replace a fraction of the generated detail with predicted observed bands."""
    if (raw.shape != (512,512,3) or prior.shape != raw.shape or
            raw.dtype != np.uint8 or prior.dtype != np.uint8 or
            weights.shape != (3,128,3) or not np.isfinite(weights).all()):
        raise ValueError('expected aligned BGR8 and three finite filter banks')
    y, red, count = signal(raw, cast_limit=1.6)
    if count < 2:
        return prior.copy(), 'unsupported'
    profile = 1 if red else 0
    p = predict(y, weights[profile])
    a = cv2.cvtColor(prior, cv2.COLOR_BGR2GRAY).astype('f')
    b, c, d = (smooth(a,s) for s in (1.,2.5,6.))
    g = np.stack([a-b,b-c,c-d],-1)
    yy,xx = np.indices(a.shape,dtype='f')
    mask = np.clip(np.minimum(168-abs(yy-278),195-abs(xx-256))/28,0,1)
    if red:
        gain = (3.,1.5,.85)
    else:
        gain = (2.3,.9,.7)
    delta = np.sum(p*np.float32(gain)-g*np.float32([.35,.65,.75]),axis=-1)
    if not red:
        delta += .45*(g[...,0]-smooth(g[...,0],1.5))
    return byte(prior+(mask*np.clip(delta,-35,35))[...,None]), 'cast' if red else 'grid'


def texture_gain(prior, candidate):
    """Relative luma contrast on three spatial scales in the central face."""
    def energy(image):
        y = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)[180:408,130:382].astype('f')
        return np.array([(y-smooth(y,s)).std() for s in (1.,2.5,6.)])
    return float(np.max(energy(candidate)/np.maximum(energy(prior), 1.)))


def screened(raw, prior, weights, evaluate, previously_accepted):
    candidate, profile = correct(raw, prior, weights)
    ratio = texture_gain(prior, candidate)
    report = None
    if profile != 'unsupported' and ratio <= 1.6:
        report = evaluate(raw, candidate[None])
    use = bool(report and report['ids'])
    info = dict(profile=profile, gain=ratio, report=report, changed=use)
    if use:
        return candidate, info
    return (prior.copy() if previously_accepted else None), info


def generate(raw, decode, weights, evaluate):
    """Correct each surviving hypothesis without manufacturing extra copies."""
    from portrait_carrier_1203 import bank
    proposals = bank(raw, decode)
    initial = evaluate(raw, proposals)
    indices = initial['ids']
    out, checks = [], []
    for i in indices or [1]:
        pic, diagnostic = screened(raw, proposals[i], weights, evaluate, bool(indices))
        checks.append(diagnostic)
        if pic is not None:
            out.append(pic)
    if len(out)>1:
        # Recheck all layout and reflection vetoes after updating fine detail.
        ids = evaluate(raw, np.stack(out))['ids']
        out = [out[j] for j in ids]
    return out, checks