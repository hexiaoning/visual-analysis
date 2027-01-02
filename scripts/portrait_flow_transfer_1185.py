"""Learn the residual displacement of predicted facial contours from other videos."""
import cv2
import numpy as np


def gray(x):
    return cv2.cvtColor(x,cv2.COLOR_BGR2GRAY)


def flow(a,b):
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    src,dst = [cv2.GaussianBlur(gray(q),(0,0),1.5) for q in (a,b)]
    f = cv2.GaussianBlur(dis.calc(src,dst,None),(0,0),4.)
    return f*np.minimum(1.,16./np.maximum(.01,np.linalg.norm(f,axis=2)))[...,None]


def features(raw,seq):
    if (raw.shape!=(512,512,3) or seq.shape!=(7,*raw.shape) or
            raw.dtype!=np.uint8 or seq.dtype!=np.uint8):
        raise ValueError("expected a single face and its seven predictions")
    def reduce(q):
        return cv2.resize(q,(64,64),interpolation=cv2.INTER_AREA)
    obs = reduce(gray(raw).astype('f'))
    shared = reduce(flow(raw,seq[3]))
    x = []
    for j in (0,3,6):
        local = shared if j==3 else reduce(flow(raw,seq[j]))
        frame = reduce(gray(seq[j]).astype('f'))
        # Multiscale match costs keep weak and conflicting matches visible.
        def norm(a):
            high = a-cv2.GaussianBlur(a,(0,0),2.)
            return high/np.sqrt(cv2.GaussianBlur(high**2,(0,0),2.)+4.)
        a,b = map(norm,(obs,frame))
        costs = []
        for dy in range(-2,3):
            for dx in range(-2,3):
                shifted = np.roll(b,(-dy,-dx),(0,1))
                costs.append(cv2.GaussianBlur(a*shifted,(0,0),1.5))
        x.append(np.dstack([local/6,shared/6,(frame-obs)/20,a,b,*costs]))
    return np.stack(x).astype('f')


def fit(samples):
    """Fit normalized ridge regression to the displacement from all seven targets."""
    xx = xy = None
    n = 0
    for x,y in samples:
        if (x.shape!=(3,64,64,32) or y.shape!=(3,7,64,64,2)
                or not np.isfinite(x).all() or not np.isfinite(y).all()):
            raise ValueError("invalid motion example")
        a = design(x)[:,20:54,14:50].reshape(-1,97).astype('d')
        b = y.mean(1)[:,20:54,14:50].reshape(-1,2).astype('d')
        xx = a.T@a if xx is None else xx+a.T@a
        xy = a.T@b if xy is None else xy+a.T@b
        n += len(a)
    if not n:
        raise ValueError("no training samples")
    return np.linalg.solve(xx+np.eye(97)*n*.005,xy).astype('f')


def design(x):
    return np.concatenate([x,x*abs(x),x*x,np.ones_like(x[...,:1])],-1)


def infer(raw,seq,weights):
    if weights.shape!=(97,2) or not np.isfinite(weights).all():
        raise ValueError("invalid weights")
    x = features(raw,seq)
    mu = design(x)@weights
    grid = np.indices(raw.shape[:2],dtype='f')[::-1].transpose(1,2,0)
    out = []
    for frame,base,learned in zip(seq[::3],x[...,:2]*6,mu):
        for field in (base,learned,2*learned-base):
            dense = cv2.resize(field,(512,512),interpolation=cv2.INTER_CUBIC)
            dense = np.clip(dense,-16.,16.)
            pic = cv2.remap(frame,grid+dense,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
            u,v = [gray(q).astype('f') for q in (raw,pic)]
            detail = .85*(u-cv2.GaussianBlur(u,(0,0),2.))+.22*(v-cv2.GaussianBlur(v,(0,0),2.))
            out.extend([pic,np.clip(np.rint(pic.astype('f')+detail[...,None]),0,255).astype('u1')])
    return np.stack(out),np.stack([x[...,:2]*6,mu])


def modes(samples,weights):
    """Principal directions of spatially coherent errors, without training textures."""
    residuals = []
    for x,y in samples:
        mu = design(x)@weights
        residuals.append((y-mu[:,None])[:,:,20:54,14:50].reshape(-1,34*36*2))
    a = np.concatenate(residuals).astype('d')
    a -= a.mean(0)
    s,u = np.linalg.eigh(a@a.T)
    # Scaled eigenvectors of feature covariance, in units of one standard deviation.
    return (u[:,-3:].T[::-1]@a/np.sqrt(len(a)-1)).reshape(3,34,36,2).astype('f')


def variations(seq,mu,basis):
    if (seq.shape!=(7,512,512,3) or seq.dtype!=np.uint8 or mu.shape!=(3,64,64,2)
            or basis.shape!=(3,34,36,2) or not np.isfinite(basis).all()
            or not np.isfinite(mu).all()):
        raise ValueError("invalid motion basis")
    grid = np.indices((512,512),dtype='f')[::-1].transpose(1,2,0)
    out = []
    for field in basis:
        mode = cv2.copyMakeBorder(field,20,10,14,14,cv2.BORDER_REPLICATE)
        for sign in (-1.,1.):
            for frame,mean in zip(seq[::3],mu):
                delta = cv2.resize(mean+sign*1.75*mode,(512,512),interpolation=cv2.INTER_CUBIC)
                q = cv2.remap(frame,grid+np.clip(delta,-16.,16.),None,cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)
                out.append(q)
    return np.stack(out)