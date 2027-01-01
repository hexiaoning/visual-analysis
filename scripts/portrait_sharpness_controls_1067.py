"""Estimate resolved face structure under both sharpening and contrast changes."""
import cv2
import numpy as np


def sharpen(gray, sigma, strength):
    y = gray.astype('f')
    return np.rint(y + strength*(y-cv2.GaussianBlur(y,(0,0),sigma))).clip(0,255).astype('uint8')


def descriptor(gray):
    """Compare gradient alignment and spatial concentration at four scales."""
    if gray.shape != (512,512) or gray.dtype != np.uint8:
        raise ValueError("expected 512px uint8 luminance")
    y = gray[160:416,96:416].astype('f')
    def mean(x):
        return cv2.resize(x,(10,8),interpolation=cv2.INTER_AREA).ravel()
    layers = []
    for s in (.7,1.5,3.,6.):
        z = cv2.GaussianBlur(y,(0,0),s)
        a,b = [cv2.Sobel(z,-1,k,1-k,scale=.125) for k in (1,0)]
        energy = a*a+b*b
        layers.append((a,b,energy,mean(energy)))
    chosen = np.argsort(layers[-1][-1])[-40:]
    stats = []
    for i,(a,b,e,p) in enumerate(layers):
        # Edge concentrations, anisotropy and cross-scale sign consistency.
        stats.extend([mean(np.sqrt(e))/np.sqrt(p+.001),
                      np.hypot(mean(a*a-b*b),2*mean(a*b))/(p+.001),
                      np.hypot(mean(a),mean(b))/np.sqrt(p+.001)])
        for c,d,_,q in layers[i+1:]:
            stats.extend([mean(a*c+b*d)/np.sqrt((p+.001)*(q+.001)),
                          np.log((p+.001)/(q+.001))])
    return np.percentile(np.stack(stats)[:,chosen],[20,50,80],axis=1).ravel()


def fit(clean, negatives):
    a,b = [np.asarray(x,dtype='d') for x in (clean,negatives)]
    if (a.shape != b.shape or a.ndim != 2 or len(a)<4 or
            not np.isfinite([a,b]).all()):
        raise ValueError("expected balanced finite training sets")
    center = .5*(a.mean(0)+b.mean(0))
    scale = np.vstack([a,b]).std(0).clip(.005)
    z = np.vstack((a-a.mean(0),b-b.mean(0))) / scale
    axis = np.linalg.solve(z.T@z/len(z)+.25*np.eye(z.shape[1]),(a.mean(0)-b.mean(0))/scale)
    norm = np.linalg.norm(axis)
    if norm < 1.e-6:
        raise ValueError("unidentifiable contrast")
    return center,axis/(norm*scale)


def score(gray, calibration):
    center,axis = calibration
    return float((descriptor(gray)-center)@axis)