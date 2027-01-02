"""Predict sub-cell luminance from local thumbnail context, with exact camera replay."""
import cv2
import numpy as np
from portrait_feature_fidelity_1051 import camera_for


def features(obs):
    camera_for(obs)
    y = cv2.cvtColor(obs.astype('f'),cv2.COLOR_BGR2GRAY)
    cells = np.lib.stride_tricks.sliding_window_view(np.pad(y,2,'reflect'),(5,5))
    rows = cells.reshape(-1,25)
    rows = rows-rows.mean(1,keepdims=True)
    rms = np.sqrt((rows**2).mean(1,keepdims=True)+36.)
    weights = np.array([.45,.8,1.,.8,.45],'f')
    return rows/rms*np.outer(weights,weights).ravel(), rms


def example(pic, obs, indices):
    cam = camera_for(obs)
    if not cam.contains(obs,pic):
        raise ValueError('training pair does not match')
    x,scale = features(obs)
    n = len(obs)
    h = 512//n
    residual = pic.astype('f')-cv2.resize(obs.astype('f'),(512,512),interpolation=cv2.INTER_CUBIC)
    target = cv2.cvtColor(residual,cv2.COLOR_BGR2GRAY)
    y = target.reshape(n,h,n,h).transpose(0,2,1,3).reshape(n*n,h*h)
    return x[indices], y[indices]/scale[indices]


def fit(x,y,groups=64):
    if (x.ndim!=2 or x.shape[1]!=25 or y.shape not in ((len(x),64),(len(x),256))
            or not np.isfinite(x).all() or not np.isfinite(y).all() or len(x)<groups):
        raise ValueError('invalid paired training data')
    # Fixed initial directions and Lloyd iterations for reproducible local experts.
    centers = x[np.random.default_rng(1173).choice(len(x),groups,replace=False)].copy()
    for _ in range(9):
        labels = np.argmin((centers**2).sum(1)-2*(x@centers.T),axis=1)
        for i in range(groups):
            subset = x[labels==i]
            if len(subset):
                centers[i] = subset.mean(0)
    slopes = []
    for i in range(groups):
        a = x[labels==i].astype('d')
        b = y[labels==i].astype('d')
        slopes.append(np.linalg.solve(a.T@a+np.eye(25)*(.003*len(a)+.01),a.T@b))
    return centers,np.array(slopes,'f')


def predict(obs,model):
    x,scale = features(obs)
    n = len(obs)
    h = 512//n
    centers,slopes = model
    if (slopes.shape!=(len(centers),25,h*h) or centers.shape!=(len(centers),25)
            or not np.isfinite(centers).all() or not np.isfinite(slopes).all()):
        raise ValueError('wrong predictor')
    w = (centers**2).sum(1)-2*(x@centers.T)
    w = np.exp((w.min(1,keepdims=True)-w)/.55)
    w /= w.sum(1,keepdims=True)
    z = np.zeros((len(x),h*h),'f')
    for i,b in enumerate(slopes):
        z += (x@b)*w[:,i,None]
    return (z*scale).reshape(n,n,h,h).transpose(0,2,1,3).reshape(512,512)


def render(obs,anchor,model,weight,sigma=0.):
    cam = camera_for(obs)
    if not cam.contains(obs,anchor) or not 0<=weight<=1 or not 0<=sigma<=8:
        raise ValueError('invalid anchor or mix')
    base = cv2.resize(obs.astype('f'),(512,512),interpolation=cv2.INTER_CUBIC)
    delta = predict(obs,model)-cv2.cvtColor(anchor.astype('f')-base,cv2.COLOR_BGR2GRAY)
    if sigma:
        # Preserve fine strands and texture from the decoder.
        delta = cv2.GaussianBlur(delta,(0,0),sigma)
    # Focus changes on the face, retaining the learned prior outside the crop.
    v,u = np.indices(delta.shape,dtype='f')
    mask = np.exp(-.5*(((u-256)/165)**8+((v-298)/160)**8))
    draft = anchor+weight*(mask*delta)[:,:,None]
    return cam.project_smooth(obs,np.rint(draft).clip(0,255).astype('u1'))