"""Jointly estimate appearance at mid-exposure and changes along a seven-point path."""
import numpy as np
import cv2
from scipy.sparse import csr_matrix
from portrait_shutter_consistency_1118 import estimate,track
from portrait_exposure_shear_1177 import transfer

TIME = np.arange(-3,4,dtype='f')/3


def training_path(frames):
    """Training only. Keep coarse registered displacements, never image patches."""
    shifts = track(frames)
    span = shifts[-1]-shifts[0]
    if np.linalg.norm(span)<6:
        return None
    y,x = np.indices((512,512),dtype='f')
    grid = np.stack((x,y),axis=-1)
    gray = [cv2.remap(cv2.cvtColor(q,cv2.COLOR_BGR2GRAY),grid+s.astype('f'),None,
                      cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT101)
            for q,s in zip(frames,shifts)]
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    path = []
    for t,z in zip(TIME,gray):
        q = dis.calc(z,gray[3],None) if t else np.zeros_like(grid)
        q -= np.median(q[192:406:4,136:377:4],axis=(0,1))
        path.append(cv2.GaussianBlur(cv2.resize(q,(32,32),interpolation=cv2.INTER_AREA),(0,0),1.))
    return span*7./6.,np.stack(path)


def operators(maps):
    """Bilinear sampling matrix and its signed first temporal moment."""
    if maps.ndim!=4 or len(maps)!=7 or maps.shape[-1]!=2 or not np.isfinite(maps).all():
        raise ValueError('expected seven finite maps')
    h,w = maps.shape[1:3]
    indices,weights = [],[]
    for m in maps:
        a,b = np.clip(m[...,0],0,w-1),np.clip(m[...,1],0,h-1)
        u,v = a.astype('i'),b.astype('i')
        for j in (0,1):
            for i in (0,1):
                indices.append(np.minimum(v+j,h-1)*w+np.minimum(u+i,w-1))
                weights.append(((1-abs(a-u-i))*(1-abs(b-v-j))/7).astype('f'))
    indices = np.stack(indices,-1).ravel()
    weights = np.stack(weights,-1)
    def matrix(values):
        op = csr_matrix((values.ravel().copy(),indices.copy(),np.arange(h*w+1,dtype='i')*28),
                        shape=(h*w,h*w))
        op.sum_duplicates()
        op.eliminate_zeros()
        return op
    return matrix(weights),matrix(weights*np.repeat(TIME,4))


def solve(measured,maps,change,steps=12):
    if (maps.shape!=(7,*measured.shape,2) or measured.ndim!=2 or not np.isfinite(measured).all()
            or not 0<=change<=1 or not 1<=steps<=40):
        raise ValueError('invalid exposure')
    a,b = operators(maps)
    at,bt = a.T.tocsr(),b.T.tocsr()
    y = measured.astype('f').ravel()
    # Conjugate gradients on a regularized block normal equation.
    def system(x):
        e = a@x[0]+change*(b@x[1])
        out = np.stack([at@e,change*(bt@e)])
        out += np.float32([.037,.11])[:,None]*x
        for j,k in enumerate((.035,.16)):
            out[j] -= k*cv2.Laplacian(x[j].reshape(measured.shape),-1,borderType=cv2.BORDER_REPLICATE).ravel()
        return out
    rhs = np.stack([at@y+.037*y,change*(bt@y)])
    x = np.stack([y,np.zeros_like(y)])
    p = r = rhs-system(x)
    rr = np.sum(r*r)
    for _ in range(steps):
        if rr<1.e-6:
            break
        q = system(p)
        alpha = rr/np.sum(p*q)
        x += alpha*p
        r = r-alpha*q
        new = np.sum(r*r)
        p = r+(new/rr)*p
        rr = new
    err = np.mean(np.abs(a@x[0]+change*(b@x[1])-y))
    return x[0].reshape(measured.shape),change*x[1].reshape(measured.shape),float(err)


def predict(raw,support,examples):
    if (raw.shape!=(512,512,3) or raw.dtype!=np.uint8 or not examples
            or any(p.shape!=(7,32,32,2)for _,p in examples)):
        raise ValueError('need a face and nonempty path library')
    y,x = np.indices((352,352),dtype='f')
    grid = np.stack([x,y],axis=-1)
    box = np.s_[112:464,80:432]
    taper = np.clip(np.minimum.reduce([x,y,351-x,351-y])/33.,0.,1.)
    crop = raw[box].astype('f')
    luma = cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
    def warp(z,m):
        return cv2.remap(z,m,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT101)
    out,stats = [],[]
    for vx,vy,_ in estimate(raw,support,2):
        v = np.float32([vx,vy])
        path = [np.median(np.stack([transfer((s,p[j]),v)[box]for s,p in examples]),axis=0)
                for j in range(7)]
        maps = []
        for t,q in zip(TIME,path):
            coords = grid-t*v*(3/7)
            maps.append(coords+warp(q,coords))
        for change in (0.,1.):
            mid,slope,error = solve(luma,np.stack(maps),change)
            stats.append([vx,vy,error])
            for j in (0,3,6):
                frame = raw.copy()
                rgb = crop+(mid+TIME[j]*slope-luma)[...,None]
                pic = crop+taper[...,None]*(warp(rgb,grid+path[j])-crop)
                frame[box] = np.rint(pic).clip(0,255).astype('u1')
                out.append(frame)
    return np.stack(out),stats


def separate(first,last,amplitude,contrast):
    """Symmetric temporal contrast about a common midpoint, with detail control."""
    if (first.shape!=(512,512,3) or last.shape!=first.shape or first.dtype!=np.uint8
            or last.dtype!=np.uint8 or not 1<=amplitude<=2 or not 0<=contrast<=1):
        raise ValueError('invalid endpoint enhancement')
    a,b = (cv2.cvtColor(pic.astype('f'),cv2.COLOR_BGR2GRAY) for pic in (first,last))
    delta = .5*(amplitude-1.)*(a-b)
    def sharpen(pic,y,d):
        band = y-cv2.GaussianBlur(y,(0,0),3.)
        offset = 24*np.tanh((d+contrast*band)/24.)
        return np.rint(pic+offset[...,None]).clip(0,255).astype('u1')
    return sharpen(first,a,delta),sharpen(last,b,-delta)


def emphasize(pool,sigma=.9):
    """Compensate temporal attenuation and limit ringing before restoring contrast."""
    if not .5<=sigma<=1.5 or pool.shape!=(12,512,512,3) or pool.dtype!=np.uint8:
        raise ValueError('expected four triplets')
    result = []
    for j in (3,9):
        for pic in separate(pool[j],pool[j+2],1.8,0.):
            low = cv2.GaussianBlur(pic.astype('f'),(0,0),sigma)
            y = cv2.cvtColor(low,cv2.COLOR_BGR2GRAY)
            contrast = y-cv2.GaussianBlur(y,(0,0),14.)
            result.append(np.rint(low+.15*contrast[...,None]).clip(0,255).astype('u1'))
    return np.stack(result)


def use_endpoints(ids):
    """Only replace the fallback when both endpoints of the same path survive."""
    if len(set(ids))!=len(ids) or any(i not in range(4) for i in ids):
        raise ValueError('invalid endpoint indices')
    return sorted(ids) in ([0,1],[2,3])