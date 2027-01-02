"""Fit intact binocular and mouth templates to one block-averaged observation."""
import cv2
import numpy as np
from portrait_preimage import BlockMeanCamera

# Aligned 512px canvas. Training crops start at (96,160).
REGIONS = ((128, 192, 256, 80), (160, 320, 192, 96))


def normalize(x):
    flat = x.reshape(len(x), -1).astype('f')
    center = flat.mean(1, keepdims=True)
    scale = np.sqrt(9 + flat.var(1, keepdims=True))
    return (flat-center)/scale, center, scale


def bend(roi, layer):
    """Move prior contours toward a fitted template without copying its texture."""
    gray = cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY)
    def detail(a):
        a = cv2.GaussianBlur(a,(0,0),1.3)
        return np.uint8(np.clip(128+2*(a-cv2.GaussianBlur(a,(0,0),9.)),0,255))
    target, source = detail(layer), detail(gray)
    def flow(a,b):
        return cv2.calcOpticalFlowFarneback(a,b,None,.5,3,23,5,7,1.5,0)
    motion = flow(target,source)
    v,u = np.indices(layer.shape,dtype='f')
    grid = np.stack([u,v],axis=-1)
    reverse = cv2.remap(flow(source,target),grid+motion,None,cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REFLECT_101)
    trust = 1/(1+np.sum((motion+reverse)**2,axis=2)/16)
    motion = cv2.GaussianBlur(motion*trust[...,None],(0,0),4.)
    taper = np.minimum(np.minimum(u,u.max()-u)/24, np.minimum(v,v.max()-v)/16)
    shift = np.sin(np.pi*.5*np.clip(taper,0,1))**2
    field = grid+shift[...,None]*6*np.tanh(motion/6)
    return cv2.remap(roi,field,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT_101)


class Anatomy:
    def __init__(self, train):
        if train.dtype != np.uint8 or train.ndim != 3 or train.shape[1:] != (288,320) or not len(train):
            raise ValueError('expected nonempty aligned training crops')
        self.train = train.copy()
        # Compute the exact sampling phase for each shift before retrieval.
        shifts = range(-12, 13, 4)
        self.offsets = [(dy, dx) for dy in shifts for dx in shifts]
        means = np.stack([cv2.boxFilter(x, cv2.CV_32F, (16,16))[::4,::4]
                          for x in self.train])
        self.tables = []
        for x,y,w,h in REGIONS:
            rows = []
            for dy,dx in self.offsets:
                u,v = (x-96+8+dx)//4, (y-160+8+dy)//4
                rows.append(means[:, v:v+h//4:4, u:u+w//4:4])
            self.tables.append(normalize(np.concatenate(rows)))

    def fit(self, obs, region, count):
        x,y,w,h = REGIONS[region]
        gray = cv2.cvtColor(obs.astype('f'), cv2.COLOR_BGR2GRAY)
        target = gray[y//16:(y+h)//16, x//16:(x+w)//16]
        z,center,scale = normalize(target[None])
        table,mu,sigma = self.tables[region]
        err = np.mean((table-z)**2, axis=1)
        best = err.reshape(-1,len(self.train)).argmin(0)
        idx = np.arange(len(best)) + best*len(best)
        pool = idx[np.argsort(err[idx], kind='stable')[:count*6]]
        # Spread plausible alternatives in contour space, limiting departure from best fit.
        chosen, layers, codes = [], [], []
        for j in pool:
            dy,dx = self.offsets[j//len(best)]
            u,v = x-96+dx, y-160+dy
            raw = self.train[j%len(best), v:v+h, u:u+w].astype('f')
            layer = (raw-mu[j])*np.clip(scale[0]/sigma[j], .5, 1.65)+center[0]
            layers.append(layer)
            edge = cv2.GaussianBlur(layer,(0,0),1.4)-cv2.GaussianBlur(layer,(0,0),4.)
            codes.append(edge[::3,::3].flatten())
        features,_,_ = normalize(np.stack(codes))
        cost = err[pool].copy()
        nearest = np.ones(len(pool),'f')*4
        for _ in range(count):
            k = int(np.argmin(cost-.12*nearest))
            chosen.append(layers[k])
            nearest = np.minimum(nearest, np.mean((features-features[k])**2, axis=1))
            cost[k] = np.inf
        return chosen

    def generate(self, obs, prior, count=4, *, geometry=True):
        if (obs.shape != (32,32,3) or obs.dtype != np.uint8 or
                prior.shape != (512,512,3) or prior.dtype != np.uint8 or
                not 1 <= count <= len(self.train)):
            raise ValueError('invalid observation, decoded prior or count')
        cam = BlockMeanCamera(16)
        base = cam.project_smooth(obs, prior)
        options = [self.fit(obs, i, count) for i in range(2)]
        out = [base]
        for pair in zip(*options):
            pic = base.astype('f')
            for layer,(x,y,w,h) in zip(pair, REGIONS):
                roi = pic[y:y+h, x:x+w]
                if geometry:
                    roi[:] = bend(roi, layer)
                    continue
                v,u = np.indices(layer.shape,dtype='f')
                taper = np.minimum(np.minimum(u,w-1-u)/24, np.minimum(v,h-1-v)/16)
                alpha = np.sin(np.pi*.5*np.clip(taper,0,1))**2
                change = layer-cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY)
                # Retain broad illumination and chroma from the single-input prior.
                change -= cv2.GaussianBlur(change,(0,0),12.)
                roi += (change*alpha)[...,None]
            out.append(cam.project_smooth(obs,np.uint8(pic.round().clip(0,255))))
        return np.stack(out)