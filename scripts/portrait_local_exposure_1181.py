"""Spatially varying single-exposure inversion for aligned faces."""
import cv2
import numpy as np
from portrait_motion_path_1178 import operators
from portrait_shutter_consistency_1118 import estimate

BOX = np.s_[136:456,96:416]


def exposure(maps, subdivisions):
    """Midpoint quadrature over seven equal intervals with linear endpoint extension."""
    if subdivisions not in (1,2,4,8):
        raise ValueError("invalid sampling rate")
    if subdivisions == 1:
        return operators(maps)[0]
    total = None
    for j in range(subdivisions):
        t = np.arange(7,dtype='f')+((j+.5)/subdivisions-.5)
        k = np.clip(np.floor(t).astype(int),0,5)
        blend = (t-k).astype('f')[:,None,None,None]
        part = operators(maps[k]+blend*(maps[k+1]-maps[k]))[0]
        total = part if total is None else total+part
    return total*(1./subdivisions)


def reconstruct(observed, maps, rounds=3, subdivisions=1):
    """Iteratively reweight first differences to favour sparse contours."""
    if (observed.ndim != 2 or maps.shape != (7,*observed.shape,2)
            or not np.isfinite(observed).all() or rounds not in (1,2,3,4)):
        raise ValueError("invalid exposure")
    op = exposure(maps.astype('f'),subdivisions)
    adj = op.T.tocsr()
    y = observed.astype('f').ravel()
    x = y.copy()
    rhs = adj@y + .004*y

    def diff(x):
        u = x.reshape(observed.shape)
        return u[1:]-u[:-1],u[:,1:]-u[:,:-1]

    def normal(v):
        r = adj@(op@v)+.004*v
        a = r.reshape(observed.shape)
        dy,dx = diff(v)
        dy *= wy
        dx *= wx
        a[1:] += dy
        a[:-1] -= dy
        a[:,1:] += dx
        a[:,:-1] -= dx
        return r

    for _ in range(rounds):
        wy,wx = (.33/np.sqrt(4.+d*d) for d in diff(x))
        p = r = rhs-normal(x)
        rr = np.sum(r*r)
        for _ in range(15):
            if rr < 1.e-6:
                break
            q = normal(p)
            alpha = rr/np.sum(p*q)
            x += alpha*p
            r = r-alpha*q
            new = np.sum(r*r)
            p = r+(new/rr)*p
            rr = new
    return x.reshape(observed.shape)


def field(shape, span, tilt, drop):
    """Seven inverse sampling grids. Modulate speed across the face."""
    if (np.shape(span)!=(2,) or not np.isfinite(span).all()
            or not -1<=tilt<=1 or not -1<=drop<=1):
        raise ValueError("bad motion")
    y,x = np.indices(shape,dtype='f')
    grid = np.stack([x,y],-1)
    u = (x+.5)/shape[1]-.5
    v = (y+.5)/shape[0]-.5
    speed = np.clip(1+2*tilt*u-2*drop*v,.25,1.75)
    path = np.linspace(-.5,.5,7,dtype='f')
    return grid-path[:,None,None,None]*speed[...,None]*np.asarray(span,'f')


def render(raw, mid):
    y,x = np.indices(mid.shape,dtype='f')
    fade = np.clip(np.minimum.reduce([x,y,len(x)-1-x,len(x)-1-y])/28.,0.,1.)
    out = raw.copy()
    delta = mid-cv2.cvtColor(raw[BOX],cv2.COLOR_BGR2GRAY).astype('f')
    out[BOX] = np.clip(np.rint(raw[BOX]+(fade*delta)[...,None]),0,255).astype('uint8')
    return out


def infer(raw, support, subdivisions=1):
    if raw.shape!=(512,512,3) or raw.dtype!=np.uint8:
        raise ValueError("expected aligned BGR8")
    obs = cv2.cvtColor(raw[BOX],cv2.COLOR_BGR2GRAY)
    candidates,params = [],[]
    for a,b,_ in estimate(raw,support,2):
        span = np.float32([a,b])*6/7
        for tilt,drop in ((0.,0.),(.65,.32),(-.65,.32)):
            maps = field(obs.shape,span,tilt,drop)
            candidates.append(render(raw,reconstruct(obs,maps,subdivisions=subdivisions)))
            params.append([*span.tolist(),tilt,drop])
    return np.stack(candidates),params