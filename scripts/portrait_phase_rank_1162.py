"""Learn a local displacement ranking from paired crops, independent of test references."""
import cv2
import numpy as np
from portrait_phase_cover_1161 import SHIFTS


def _tiles(family, limit):
    if not isinstance(limit, int) or not 1 <= limit <= len(family.order):
        raise ValueError('invalid number of tiles')
    y,x = np.divmod(family.order[:limit],32)
    v,u = np.indices((16,16))
    return 16*y[:,None]+v.ravel(),16*x[:,None]+u.ravel()


def _mono(pic):
    return cv2.cvtColor(pic,cv2.COLOR_BGR2GRAY).astype('f')


def _blur(y,s):
    return cv2.GaussianBlur(y,(0,0),s)


def features(family, limit=32):
    v,u = _tiles(family,limit)
    y = _mono(family.pic)
    m = cv2.resize(_mono(family.obs),(512,512),interpolation=cv2.INTER_CUBIC)
    bands = [_blur(y,t) for t in (1.,2.5,6.,12.)]
    guides = [y-bands[0], *np.subtract(bands[:-1],bands[1:]), m-_blur(m,8.)]
    a = np.stack([g[v,u] for g in guides],axis=1)
    e = np.sqrt(1+(a*a).mean(-1))
    a /= e[:,:,None]
    shifted = np.stack([family.band[v-dy,u-dx] for dx,dy in SHIFTS],axis=1)
    shifted *= family.weight[v,u][:,None]
    shifted /= np.sqrt(1+np.mean(shifted**2,axis=-1,keepdims=True))
    corr = shifted @ a.transpose(0,2,1)/256
    xy = np.array(SHIFTS,dtype='f')
    dy = np.broadcast_to(xy[:,1],corr.shape[:2])
    dx = xy[:,0]*np.sign(u[:,:1]-256)
    r = dx**2+dy**2
    basis = np.concatenate((corr,corr**2,np.stack([dx,dy,r,dx*dy,dy**2],axis=-1)),axis=-1)
    # Center within each tile to fit relative utility, not absolute image quality.
    context = np.column_stack([np.ones(limit),np.log(e),v[:,0]>300,e[:,0]/e[:,1]])
    expanded = (basis[:,:,:,None]*context[:,None,None,:]).reshape(limit,len(SHIFTS),-1)
    return expanded-expanded.mean(1,keepdims=True)


def training_pair(family, aligned, limit=64):
    if aligned.shape != family.pic.shape or aligned.dtype != np.uint8:
        raise ValueError('invalid training target')
    v,u = _tiles(family,limit)
    lum = _mono(aligned)
    target = (lum-_blur(lum,1.))[v,u]
    y = _mono(family.pic)
    base = (y-_blur(y,1.))[v,u]
    values = []
    for dx,dy in SHIFTS:
        delta = (np.roll(family.band,(dy,dx),axis=(0,1))-family.band)*family.weight
        a = base+(delta-_blur(delta,1.))[v,u]
        values.append(np.sum(2*a*target-.2*a*a,axis=1))
    values = np.stack(values,axis=1)
    values /= (256+np.sum(base**2+target**2,axis=1,keepdims=True))
    return features(family,limit),values-values.mean(1,keepdims=True)


def fit(pairs, penalty=5.):
    if not np.isfinite(penalty) or penalty<=0:
        raise ValueError('positive penalty required')
    gram = rhs = None
    for x,y in pairs:
        if x.shape[:2]!=y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError('invalid samples')
        x = x.reshape(-1,x.shape[-1])
        if gram is None:
            gram = np.eye(x.shape[-1])*penalty
            rhs = np.zeros(x.shape[-1])
        gram += x.T@x
        rhs += x.T@y.ravel()
    if gram is None:
        raise ValueError('missing samples')
    return np.linalg.solve(gram,rhs)


def predict(family, model, limit=32):
    x = features(family,limit)
    if model.shape!=(x.shape[-1],) or not np.isfinite(model).all():
        raise ValueError('invalid weights')
    return (x@model).argmax(1).tolist()


def alternatives(family, models, limit=32):
    """Decode a panel of independently fitted predictors, reusing shifted tiles."""
    x = features(family,limit)
    if (models.ndim!=2 or not len(models) or models.shape[1]!=x.shape[-1]
            or not np.isfinite(models).all()):
        raise ValueError('invalid predictors')
    codes = (x@models.T).argmax(1).T
    return codes


def render(family, codes):
    if (codes.ndim!=2 or not len(codes) or codes.shape[1]>len(family.order)
            or not np.issubdtype(codes.dtype,np.integer)
            or np.any((codes<0)|(codes>=len(SHIFTS)))):
        raise ValueError('invalid shift addresses')
    out = np.repeat(family.pic[None],len(codes),axis=0)
    for j in np.unique(codes):
        if j==0:
            continue
        pic = family.variant(j)
        for row,col in zip(*np.where(codes==j)):
            y,x = divmod(int(family.order[col]),32)
            area = np.s_[16*y:16*y+16,16*x:16*x+16]
            out[row][area] = pic[area]
    return out