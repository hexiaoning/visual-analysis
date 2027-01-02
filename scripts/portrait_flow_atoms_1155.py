"""Shared residual vector quantization of portrait displacement and contrast patches."""
import cv2
import numpy as np
from portrait_flow_lattice_1154 import Family, estimate, structure

N = 18*20
D = 8*8*3


def flatten(t):
    if t.shape!=(144,160,3) or not np.isfinite(t).all():
        raise ValueError('expected finite 2px lattice')
    return t.reshape(18,8,20,8,3).transpose(0,2,1,3,4).reshape(N,D)


def blocks(field):
    if field.shape!=(288,320,3) or not np.isfinite(field).all():
        raise ValueError('invalid displacement field')
    t = cv2.resize(field.astype('f'),(160,144),interpolation=cv2.INTER_AREA)
    return flatten(np.clip(t,[-12,-12,-1],[12,12,1])*np.float32([1,1,3])).astype('f')


def nearest(x, centers):
    return np.argmin((centers*centers).sum(1)-2*x@centers.T,axis=1)


def train(samples, stages=8, size=64):
    if not (1<=stages<=16 and 2<=size<=256):
        raise ValueError('invalid codebook dimensions')
    x = np.concatenate([blocks(a) for a in samples])
    rng = np.random.default_rng(1155)
    result = []
    for _ in range(stages):
        c = x[rng.choice(len(x),size,replace=False)]
        c[0] = 0
        for _ in range(7):
            labels = nearest(x,c)
            for k in range(1,size):
                group = x[labels==k]
                if len(group):
                    c[k] = group.mean(0)
        result.append(c)
        x -= c[nearest(x,c)]
    return np.stack(result)


def encode(x, book):
    if (x.shape!=(N,D) or not np.isfinite(x).all() or book.ndim!=3
            or book.shape[2]!=D or not 1<=len(book)<=16 or not 2<=book.shape[1]<=256
            or not np.isfinite(book).all()):
        raise ValueError('expected one portrait field')
    residual = x.copy().astype('f')
    codes = []
    for stage in book:
        idx = nearest(residual,stage)
        residual -= stage[idx]
        codes.append(idx)
    return np.array(codes,dtype='uint8')


def decode(codes, book):
    if (codes.ndim!=2 or codes.dtype!=np.uint8 or codes.shape[1]!=N or
            book.ndim!=3 or book.shape[2]!=D or not 0<len(codes)<=len(book)
            or codes.max()>=book.shape[1] or not np.isfinite(book).all()):
        raise ValueError('invalid patch indices or codebook')
    patches = sum(stage[idx] for idx,stage in zip(codes,book))
    t = patches.reshape(18,20,8,8,3).transpose(0,2,1,3,4).reshape(144,160,3)
    # Smooth only at patch boundaries, retaining sub-cell variation inside.
    y,x = np.indices(t.shape[:2])
    edge = np.isin(x%8,[0,7])|np.isin(y%8,[0,7])
    t[edge] = cv2.GaussianBlur(t,(3,3),.7)[edge]
    return np.int8(np.clip(np.rint(t*[2,2,8/3]),[-24,-24,-8],[24,24,8]))


def cues(obs,prior):
    """Cell residuals and decoded structure at each 16px sampling site."""
    f = Family(obs,prior)
    def gray(pic):
        return cv2.cvtColor(pic.astype('f'),cv2.COLOR_BGR2GRAY)
    residual = gray(obs)-gray(f.camera.forward(prior))
    patch = np.lib.stride_tricks.sliding_window_view(residual,(3,3))[9:27,5:25].reshape(N,9)
    intensity = gray(obs)[10:28,6:26].reshape(N,1)
    a,rms = structure(f.base)
    coarse = cv2.resize(a,(80,72),interpolation=cv2.INTER_AREA)
    profile = coarse.reshape(18,4,20,4).transpose(0,2,1,3).reshape(N,16)
    contrast = cv2.resize(rms,(20,18),interpolation=cv2.INTER_AREA).reshape(N,1)
    v,u = np.indices((18,20),dtype='f')
    return np.column_stack([patch/6,profile,intensity/70,contrast/12,u.ravel()/4,v.ravel()/4]).astype('f')


def propose(obs, prior, book, features, library):
    f = Family(obs,prior)
    yield f.base
    x = cues(obs,prior)
    if (features.shape!=(len(library),x.shape[1]) or library.shape[1:]!=(len(book),)
            or len(library)<16 or not np.isfinite(features).all()):
        raise ValueError('invalid training library')
    score = (features**2).sum(1)-2*x@features.T
    order = np.argsort(score,axis=1)[:,:16]
    # Average before rounding lattice values so resampling doesn't blur the portrait.
    modes = [decode(library[ids].T,book).astype('f') for ids in order.T]
    center = np.mean(modes,axis=0)
    yield f.render(np.int8(np.rint(center)))
    for mode in modes[:3]:
        yield f.render(np.int8(np.rint(.55*mode+.45*center)))