"""Conditional local detail covariance from independent real exposures."""
import cv2
import numpy as np

SIZE = 12


def band(gray):
    a = gray.astype('f')
    return a-cv2.GaussianBlur(a,(0,0),2.6)


def patches(a, y, x):
    return np.lib.stride_tricks.sliding_window_view(a,(SIZE,SIZE))[y,x].reshape(-1,SIZE**2)


def features(gray, y, x):
    a = patches(band(gray),y,x)
    scale = np.sqrt(np.mean(a*a,1,keepdims=True)+4.)
    coarse = patches(gray.astype('f'),y,x).reshape(-1,4,3,4,3).mean((2,4)).reshape(-1,16)
    coarse -= coarse.mean(1,keepdims=True)
    norm = np.sqrt(np.mean(coarse**2,1,keepdims=True)+16.)
    return np.hstack([coarse/norm, np.log(norm/scale),np.log(scale)]), a/scale, scale


def sample(frames, valid, rng, count=1200):
    if (frames.shape != (5,512,512) or frames.dtype != np.uint8 or
            valid.shape != (512,512) or not np.isfinite(valid).all()):
        raise ValueError('expected a blur and four short exposures')
    safe = cv2.erode((valid>=.999).astype('uint8'),np.ones((27,27),'uint8'))
    y,x = np.where(safe[176:414,112:388])
    if not len(x):
        raise ValueError('no supported training region')
    i = rng.integers(len(x),size=count)
    y,x = y[i]+170,x[i]+106
    desc,a,scale = features(frames[0],y,x)
    target = np.stack([patches(band(g),y,x)/scale for g in frames[1:]],1)
    return desc,a,np.clip(target,-12.,12.)


def fit(desc, a, target, classes=48):
    if (len(a)<classes*16 or a.shape!=(len(desc),144) or desc.shape[1]!=18
            or target.shape!=(len(a),4,144) or classes<1):
        raise ValueError('insufficient or malformed paired patches')
    rng = np.random.default_rng(1110)
    centers = desc[rng.choice(len(desc),classes,replace=False)]
    for _ in range(10):
        cost = (centers*centers).sum(1)-2*(desc@centers.T)
        labels = cost.argmin(1)
        centers = np.stack([desc[labels==k].mean(0) if np.any(labels==k) else centers[k]
                            for k in range(classes)])
    slopes,filters = [],[]
    for k in range(classes):
        keep = labels==k
        if keep.sum()<64:
            keep = np.argsort(cost[:,k])[:min(128,len(desc))]
        x,t = a[keep],target[keep]
        # Conditional mean, then the covariance of deviations within a frame
        # and between frames. A donor can contribute only along supported modes.
        gram = x.T@x
        slope = np.linalg.solve(gram+.15*len(x)*np.eye(144),x.T@t.mean(1)).astype('f')
        errors = (t-(x@slope)[:,None]).reshape(-1,144)
        cov = errors.T@errors/len(errors)
        eig,u = np.linalg.eigh(cov)
        gain = np.maximum(eig,0.)/(np.maximum(eig,0.)+1.)
        slopes.append(slope)
        filters.append((u*gain)@u.T)
    return centers,np.stack(slopes),np.stack(filters)


def reconstruct(gray, donors, valid, model):
    if (gray.shape!=(512,512) or gray.dtype!=np.uint8 or donors.ndim!=3 or
            donors.shape[1:]!=gray.shape or donors.dtype!=np.uint8 or not len(donors)
            or valid.shape!=gray.shape or not np.isfinite(valid).all()):
        raise ValueError('invalid portrait or support')
    centers,slopes,filters = model
    y,x = np.mgrid[128:440:4,80:424:4].reshape(2,-1)
    desc,a,scale = features(gray,y,x)
    dist = (centers*centers).sum(1)-2*(desc@centers.T)
    labels = dist.argmin(1)
    obs = np.stack([patches(band(d),y,x)/scale for d in donors])
    mean = np.empty_like(a)
    deviation = np.empty_like(obs)
    for k in np.unique(labels):
        keep = labels==k
        mean[keep] = a[keep]@slopes[k]
        deviation[:,keep] = (obs[:,keep]-mean[keep])@filters[k]
    detail = np.concatenate([mean[None],deviation])*scale
    weight = np.outer(np.hanning(SIZE),np.hanning(SIZE)).astype('f')
    out = np.zeros((len(detail),512,512),'f')
    total = np.zeros_like(gray,'f')
    for j in range(SIZE):
        for i in range(SIZE):
            out[:,y+j,x+i] += weight[j,i]*detail[:,:,j*SIZE+i]
            total[y+j,x+i] += weight[j,i]
    out /= np.maximum(total,1.e-8)
    alpha = np.clip(total,0.,1.)*(valid>=.999)
    return out[0],out[1:],alpha


def render(raw, donors, valid, model):
    def mono(pic):
        return cv2.cvtColor(pic,cv2.COLOR_BGR2GRAY)
    ys = np.stack([mono(d) for d in donors])
    mean,deviations,alpha = reconstruct(mono(raw),ys,valid,model)
    result = []
    for strength in (0.,1.,1.6):
        for donor,y,q in zip(donors,ys,deviations):
            correction = alpha*(mean+strength*q-band(y))
            result.append(np.rint(donor+correction[...,None]).clip(0,255).astype('uint8'))
    return np.stack(result)


def rank_details(pics, screen):
    """Prefer coherent edges in the weakest feature, after replay gates."""
    from portrait_decoder_agreement_1108 import contour_strength
    from portrait_exposure_replay_1038 import choose
    if len(pics) != len(screen['rows']) or len(pics)!=16:
        raise ValueError('expected four donors with four variants')
    strength = np.stack([contour_strength(p) for p in pics])
    relative = np.log((strength+1.)/(np.median(strength[:4],0)+1.))
    values = []
    for r,q in zip(screen['rows'],relative):
        passed = r['clear'] and r['detector']>=.32 and min(r['eye'],r['train'])>=.55
        values.append(float(q.min()+q.mean()+r['eye']+r['train']) if passed else None)
    return choose(values, [(j,k)for j,k in screen['links']if j%4!=k%4])


def route(raw, pics, screen, calibration):
    """Avoid adding contrast where the input already passes the clarity test."""
    from portrait_reference_gate_1031 import features, resolved
    if resolved(features(raw),calibration):
        rows = [dict(r,clear=bool(r['clear'] and i<4)) for i,r in enumerate(screen['rows'])]
        basic = rank_details(pics,dict(screen,rows=rows))
        if basic:
            return basic
    return rank_details(pics,screen)