"""Overlapping, contrast-normalized detail patches for single-thumbnail inference."""
import cv2
import numpy as np

from portrait_feature_fidelity_1051 import camera_for, refine_blocks


def features(low, rows, cols):
    windows = np.lib.stride_tricks.sliding_window_view(low,(6,6))
    x = windows[rows-3,cols-3].reshape(-1,36).astype('f')
    x -= x.mean(1,keepdims=True)
    contrast = np.sqrt(25.+(x*x).mean(1,keepdims=True))
    coords = np.column_stack([rows,cols]).astype('f')/len(low)
    w = np.float32([.25,.6,1.,1.,.6,.25])
    return np.column_stack([x/contrast*np.outer(w,w).ravel(),
                            np.log(contrast)*.35,coords*3.]), contrast[:,0]


class Atlas:
    """The archive contains only training luminance detail and matching descriptors."""

    def __init__(self, train, size):
        if (train.ndim!=3 or train.shape[1:]!=(512,512) or not len(train)
                or train.dtype!=np.uint8 or size not in (32,64)):
            raise ValueError('expected grayscale 512px training examples and 32/64px grid')
        self.size = size
        scale = 512//size
        rows,cols = np.mgrid[size//4:7*size//8,3*size//16:13*size//16].reshape(2,-1)
        self.rows,self.cols = rows*scale,cols*scale
        desc, contrasts = [], []
        self.residual = np.empty_like(train,dtype=np.int8)
        for i,pic in enumerate(train):
            low = cv2.resize(pic,(size,size),interpolation=cv2.INTER_AREA)
            f,c = features(low,rows,cols)
            desc.append(f)
            contrasts.append(c)
            up = cv2.resize(low,(512,512),interpolation=cv2.INTER_CUBIC)
            self.residual[i] = (pic.astype('h')-up).clip(-80,80)
        self.contrast = np.concatenate(contrasts)
        self.desc = np.concatenate(desc)
        cv2.setRNGSeed(1052)
        self.index = cv2.flann_Index(self.desc,dict(algorithm=1,trees=4))

    def layers(self, obs):
        scale = camera_for(obs).scale
        if self.size != len(obs):
            raise ValueError('unexpected input grid')
        y,x = np.mgrid[self.size//4:7*self.size//8:2,3*self.size//16:13*self.size//16:2].reshape(2,-1)
        f,c = features(cv2.cvtColor(obs,cv2.COLOR_BGR2GRAY),y,x)
        ids,d = self.index.knnSearch(f,12,params=dict(checks=160))
        # Use a different training example for the second patch wherever possible.
        sources,loc = np.divmod(ids,len(self.rows))
        alt = np.argmax(sources != sources[:,:1],axis=1)
        r = 2*scale
        g = np.sin(np.pi*(np.arange(2*r)+.5)/(2*r))**2
        window = np.outer(g,g).astype('f')
        mass = np.zeros((512,512),'f')
        acc = np.zeros((3,512,512),'f')
        for j,(v,u) in enumerate(zip(y*scale,x*scale)):
            area = np.s_[v-r:v+r,u-r:u+r]
            sy,sx = self.rows[loc[j]],self.cols[loc[j]]
            z = np.stack([self.residual[k,b-r:b+r,a-r:a+r]
                          for k,b,a in zip(sources[j],sy,sx)]).astype('f')
            z *= np.clip(c[j]/self.contrast[ids[j]],.45,1.9)[:,None,None]
            # Centered, normalized averaging of close neighbors.
            w = np.exp(-(d[j]-d[j,0])/(.2+d[j,0]*.35))
            mean = np.einsum('i,ijk->jk',w/w.sum(),z)
            acc[(slice(None),)+area] += np.stack([mean,z[0],z[alt[j]]])*window
            mass[area] += window
        return acc/np.maximum(mass,.9)

    def synthesize(self, obs, weights):
        cam = camera_for(obs)
        a = cv2.resize(obs,(512,512),interpolation=cv2.INTER_CUBIC).astype('f')
        layers = self.layers(obs)
        base = refine_blocks(obs,a,weights)[0].astype('f') if self.size==64 else a
        mean = a+layers[0,...,None]
        out = []
        for k in (0,1,2):
            guide = mean if k==0 else a+layers[k,...,None]
            pred = .22*base+.78*guide
            prior = np.clip(np.rint(pred),0,255).astype('uint8')
            out.append(cam.project_smooth(obs,prior))
        return np.stack(out)


def guided(obs, patches, decode):
    """Decode two local detail hypotheses and restore the measured block constraints."""
    cam = camera_for(obs)
    if patches.shape != (3,512,512,3) or not all(cam.contains(obs,x) for x in patches):
        raise ValueError('expected three consistent guides')
    out = []
    for x in patches[1:]:
        prior = decode(x)
        projected = cam.project_smooth(obs,prior)
        # Keep the estimated contour where the two inputs agree, avoiding
        # direct substitution of a single donor's sharp boundaries.
        a = patches[0].astype('f')
        b = projected.astype('f')
        residual = b-a
        broad = cv2.GaussianBlur(residual,(0,0),2.)
        estimate = a+.55*broad+.32*(residual-broad)
        gray = cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
        detail = gray-cv2.GaussianBlur(gray,(0,0),2.)
        estimate += .65*detail[...,None]
        soft = np.clip(np.rint(estimate),0,255).astype('uint8')
        out.extend([projected,cam.project_smooth(obs,soft)])
    return np.stack(out)


def sharpen(obs, patches):
    """Recover fine contrast lost through windowing, limiting overshoot by local range."""
    cam = camera_for(obs)
    if patches.shape != (3,512,512,3) or not all(cam.contains(obs,x) for x in patches):
        raise ValueError('expected three consistent guides')
    out = []
    for x in patches[1:]:
        y = cv2.cvtColor(x,cv2.COLOR_BGR2GRAY).astype('f')
        u = cv2.GaussianBlur(y,(0,0),1.1)
        v = cv2.GaussianBlur(y,(0,0),2.6)
        kernel = np.ones((11,11),'uint8')
        limit = 1.+.32*(cv2.dilate(u,kernel)-cv2.erode(u,kernel))
        for gain in (1.,1.8):
            shift = limit*np.tanh((gain*(y-u)+.35*(u-v))/limit)
            z = np.clip(np.rint(x+shift[...,None]),0,255).astype('uint8')
            out.append(cam.project_smooth(obs,z))
    return np.stack(out)


def coherent(obs, decoded):
    """Add fine texture locally using agreement of the intermediate frequency band."""
    cam = camera_for(obs)
    if decoded.shape != (4,512,512,3) or not all(cam.contains(obs,x) for x in decoded):
        raise ValueError('expected two aligned pairs')
    def smooth(x,s):
        return cv2.GaussianBlur(x,(0,0),s)
    out = []
    for a,b in zip(decoded[::2],decoded[1::2]):
        y,z = [cv2.cvtColor(x,cv2.COLOR_BGR2GRAY).astype('f') for x in (a,b)]
        u,v = [smooth(t,1.3)-smooth(t,4.) for t in (y,z)]
        xx,yy,xy = [smooth(t,5.) for t in (u*u,v*v,u*v)]
        agree = np.clip(xy/np.sqrt((xx+.1)*(yy+.1)),0.,1.)
        fine = y-smooth(y,1.15)
        base = z-smooth(z,1.15)
        need = np.clip(1.-np.sqrt((smooth(base*base,5.)+.1)/
                                  (smooth(fine*fine,5.)+.1)),0.,1.)
        for factor in (.45,.85):
            delta = factor*need*agree*fine
            x = np.clip(np.rint(b+delta[...,None]),0,255).astype('uint8')
            out.append(cam.project_smooth(obs,x))
    return np.stack(out)


def restore(obs, atlas, weights, decode, calibration, detect):
    """Prefer the established edge branch. Only use patch guidance after abstention."""
    from portrait_feature_fidelity_1051 import edge_mix, exact_screen, phase_input
    cam = camera_for(obs)
    if cam.scale==8:
        prior = cam.project_smooth(obs,decode(phase_input(obs,0)))
        options = edge_mix(obs,prior,weights)
        record = exact_screen(obs,options,calibration,detect)
        if record['ids']:
            return options, dict(record, branch='edge')
    candidates = guided(obs,atlas.synthesize(obs,weights),decode)
    if cam.scale==8:
        extras = coherent(obs,candidates)
        record = exact_screen(obs,extras,calibration,detect)
        if record['ids']:
            return extras, dict(record, branch='local')
    record = exact_screen(obs,candidates,calibration,detect)
    return candidates, dict(record, branch='guided')