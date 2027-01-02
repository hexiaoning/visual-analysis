"""Local portrait detail regressors and shutter modes fitted on paired exposures."""
import cv2
import numpy as np
from portrait_display_probes_1115 import gray, smooth, byte


def design(raw, prior):
    if raw.shape != (512,512,3) or prior.shape != raw.shape or raw.dtype != np.uint8 or prior.dtype != np.uint8:
        raise ValueError('expected two aligned BGR8 crops')
    y = gray(raw)
    p = gray(prior)
    rows = []
    for a in (y,p):
        levels = [a]+[smooth(a,r) for r in (1.,2.5,6.,14.)]
        rows.extend(u-v for u,v in zip(levels,levels[1:]))
    # Local contrast and agreement predict which frequencies to trust.
    def avg(t):
        return cv2.blur(t,(29,29))
    a,b = y-smooth(y,6.),p-smooth(p,6.)
    strength = np.sqrt((avg(a*a)+1.)/(avg(b*b)+1.)).clip(.15,1.5)
    agreement = (2*avg(a*b)/(avg(a*a+b*b)+2.)).clip(0.,1.)
    rows.extend(r*strength for r in rows[:8])
    rows.extend(r*agreement for r in rows[:8])
    # Opposed gradients let the upper and lower regions move independently.
    v,u = np.indices(y.shape,dtype='f')
    gates = [np.tanh((u-256.)/36.),np.tanh((v-290.)/30.)]
    for radius in (1.,3.):
        t = smooth(y,radius)
        for k in (0,1):
            g = cv2.Sobel(t,-1,k,1-k,scale=.125)
            rows.extend(g*mask for mask in gates)
    return np.stack(rows,-1)


def moments(raw, prior, refs, masks):
    if (refs.shape != (7,512,512,3) or refs.dtype != np.uint8 or
            masks.shape != refs.shape[:3] or not np.isfinite(masks).all()):
        raise ValueError('expected seven reference frames with masks')
    features = design(raw,prior)
    y = gray(raw)
    valid = cv2.erode((masks.min(0)>=.999).astype('uint8'),np.ones((17,17),'uint8'))
    area = np.s_[152:424:2,110:402:2]
    use = valid[area].astype(bool)
    if use.sum()<4096:
        raise ValueError('insufficient common pixels')
    x = features[area][use].astype(float)
    delta = []
    for q in refs:
        error = gray(q)-y
        delta.append((error-smooth(error,14.))[area][use])
    t = np.stack(delta,-1).astype(float)
    return x.T@x/len(x), x.T@t/len(x)


def fit(samples):
    """Whiten coefficients by expected pixel energy before extracting modes."""
    if len(samples)<2:
        raise ValueError('expected multiple training inputs')
    gram = np.mean([a for a,b in samples],0)
    if gram.shape != (32,32) or not np.isfinite(gram).all():
        raise ValueError('invalid feature covariance')
    metric = gram+np.eye(len(gram))*.25
    root = np.linalg.cholesky(metric)
    solutions = []
    for a,b in samples:
        if a.shape != gram.shape or b.shape != (32,7) or not np.isfinite(b).all():
            raise ValueError('invalid training moments')
        solutions.append(np.linalg.solve(.7*a+.3*gram+np.eye(len(a))*.25,b))
    weights = np.stack(solutions)
    center = np.linalg.solve(metric,np.mean([b.mean(1) for a,b in samples],0))
    # Remove static differences between the training subjects.
    shifts = weights-weights.mean(axis=2,keepdims=True)
    cloud = shifts.transpose(0,2,1).reshape(-1,len(gram))@root
    _,_,basis = np.linalg.svd(cloud,full_matrices=False)
    radii = np.quantile(abs(cloud@basis[:2].T),.9,axis=0)
    axes = np.linalg.solve(root.T,basis[:2].T*radii).T
    return np.stack([center,*axes]).astype('f')


def generate(raw, prior, support, model):
    if (support.shape != (512,512) or not np.isfinite(support).all()
            or model.shape != (3,32) or not np.isfinite(model).all()):
        raise ValueError('invalid support or model')
    y = gray(raw)
    x = design(raw,prior)
    correction,first,second = (x@model.T).transpose(2,0,1)
    support = cv2.erode((support>=.999).astype('f'),np.ones((13,13),'uint8'))
    weight = support*smooth(support,3.)
    def picture(delta):
        return byte(raw.astype('f')+(weight*np.clip(delta,-45.,45.))[...,None])
    # Match mid-frequency contrast without copying the prior's entire shape.
    g = gray(prior)
    fine = g-smooth(g,1.4)
    def rms(a):
        return np.sqrt(cv2.blur(a*a,(25,25))+.16)
    detail = fine*np.minimum(1.,rms(y-smooth(y,2.))/rms(fine))
    out = [picture(g-y),picture(correction)]
    for delta in (0.,first,-first,second,-second):
        for gain in (.35,.8):
            out.append(picture(correction+delta+gain*detail))
    return np.stack(out)