"""Average compatible contours per region before projecting to the measured image."""
import cv2
import numpy as np
from portrait_null_ensemble_1167 import ROI, band, support
from portrait_feature_fidelity_1051 import camera_for

# Coordinates within the fixed central crop.
WINDOWS = ((129,105,58,39),(255,105,58,39),(192,242,86,47))


def register(image, reference, box, radius=5):
    x,y,w,h = box
    center = reference[y-h:y+h,x-w:x+w]
    source = image[y-h-radius:y+h+radius,x-w-radius:x+w+radius]
    corr = cv2.matchTemplate(source,center,cv2.TM_CCORR_NORMED)
    v,u = np.indices(corr.shape)-radius
    j = np.unravel_index(np.argmax(corr-.001*(u*u+v*v)),corr.shape)
    return int(u[j]),int(v[j])


def build(library, modes, neighbors=12):
    if (library.ndim!=3 or library.shape[1:]!=(320,384) or library.dtype!=np.uint8
            or not 1<=neighbors<=len(library) or not len(modes)
            or any(not 0<=j<len(library) for j in modes)):
        raise ValueError('invalid dictionary')
    residual = np.stack([band(x) for x in library])
    means = np.zeros((2,len(modes),320,384),'f')
    denom = np.zeros((320,384),'f')
    yy,xx = np.indices(denom.shape,dtype='f')
    for box in WINDOWS:
        x,y,w,h = box
        weight = np.exp(-.5*(((xx-x)/w)**4+((yy-y)/h)**4))
        denom += weight
        features = np.stack([cv2.resize(r[y-h:y+h,x-w:x+w],(30,18),
                                        interpolation=cv2.INTER_AREA) for r in residual])
        features = features.reshape(len(library),-1)
        features /= np.maximum(1.,np.linalg.norm(features,axis=1,keepdims=True))
        for k,j in enumerate(modes):
            ids = np.argsort(-(features@features[j]),kind='stable')[:neighbors]
            for index in ids:
                r = residual[index]
                dx,dy = register(r,residual[j],box)
                means[0,k] += weight*r
                means[1,k] += weight*np.roll(r,(-dy,-dx),axis=(0,1))
    means /= np.maximum(denom,.01)*neighbors
    return means


def render(obs, anchor, centers):
    cam = camera_for(obs)
    if (not cam.contains(obs,anchor) or centers.ndim!=3 or centers.shape[1:]!=(320,384)
            or not np.isfinite(centers).all()):
        raise ValueError('invalid center bank or anchor')
    original = band(cv2.cvtColor(anchor[ROI],cv2.COLOR_BGR2GRAY))
    mask = support()
    for center in centers:
        new = anchor.copy()
        change = mask*(center-original)
        new[ROI] = np.rint(new[ROI]+change[...,None]).clip(0,255)
        yield cam.project_smooth(obs,new)


def recover(obs, anchor, candidate):
    """Return fine structure only where the two images agree on edge direction."""
    cam = camera_for(obs)
    if not all(cam.contains(obs,x) for x in (anchor,candidate)):
        raise ValueError('inconsistent input')
    def gray(pic):
        return cv2.cvtColor(pic[ROI],cv2.COLOR_BGR2GRAY).astype('f')
    def grad(y):
        s = cv2.GaussianBlur(y,(0,0),2.)
        return np.stack([cv2.Sobel(s,-1,j,1-j,scale=.125) for j in (1,0)],-1)
    def dot(a,b):
        return cv2.boxFilter((a*b).sum(-1),-1,(9,9))
    a,b = gray(anchor),gray(candidate)
    u,v = grad(a),grad(b)
    match = np.clip(dot(u,v)/np.sqrt((dot(u,u)+1.)*(dot(v,v)+1.)),0,1)
    def high(y):
        return y-cv2.GaussianBlur(y,(0,0),1.6)
    delta = support()*(match*high(a)+(.45-match)*high(b))
    x = candidate.copy()
    x[ROI] = np.rint(x[ROI]+delta[...,None]).clip(0,255)
    return cam.project_smooth(obs,x)


def enhance(obs, candidate):
    """Apply modest local luminance contrast to averaged details before replay."""
    cam = camera_for(obs)
    if not cam.contains(obs,candidate):
        raise ValueError('inconsistent candidate')
    y = cv2.cvtColor(candidate[ROI],cv2.COLOR_BGR2GRAY).astype('f')
    delta = .25*support()*(y-cv2.GaussianBlur(y,(0,0),1.4))
    x = candidate.copy()
    x[ROI] = np.rint(x[ROI]+delta[...,None]).clip(0,255)
    return cam.project_smooth(obs,x)