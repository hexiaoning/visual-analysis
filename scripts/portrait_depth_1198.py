"""Estimate paired dark contours under motion using only the measured crop."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from portrait_contour_budget_1191 import plane,blur


def model(p,x,y,phase):
    cx,cy,span,tilt,rx,ry,slope,left,right,vx,vy = p
    dx,dy = x-cx-phase*vx,y-cy-phase*vy
    total = 0.
    for side,depth in ((-1,left),(1,right)):
        u = dx-side*span
        v = dy-side*tilt+side*slope*u
        r = (u/rx)**2+(v/ry)**2
        total = total+depth*np.exp(-.69*r**1.6)
    return total


def estimate(raw,motion):
    y = plane(raw)
    v = np.asarray(motion,float)
    if v.shape!=(2,) or not np.isfinite(v).all() or not 1<=np.linalg.norm(v)<=65:
        raise ValueError("Invalid shutter motion")
    # The fit uses the merged observation only, not either predicted endpoint.
    b,a = np.mgrid[278:350:2,198:314:2]
    obs = y[b,a].astype(float)
    phase = np.arange(-3,4)[:,None,None]/7.
    def band(q):
        return q-blur(q,3.5)
    center = np.array([256.,314.,19.,0.,7.,4.6,.25,57.,57.,*v])
    reg = np.array([12.,10.,3.,2.,1.7,1.2,.22,23.,23.,7.,7.])
    lower = np.r_[230,290,12,-6,4,2.5,-.4,5,5,v-15]
    upper = np.r_[282,338,26,6,11,8,.7,110,110,v+15]
    def residual(p):
        pred = model(p,a,b,phase).mean(0)
        return np.r_[band(obs+pred).ravel(),13.*(p-center)/reg]
    def run(p):
        return least_squares(residual,p,bounds=(lower,upper),max_nfev=35)
    # Multi-start avoids fitting the brightest part of the nose instead of the flanks.
    fits = [run(center+np.r_[0.,dy,np.zeros(9)]) for dy in (-7.,0.,7.)]
    best = min(fits,key=lambda t:t.cost)
    baseline = np.sum(band(obs)**2)
    return best.x,float(1.-2.*best.cost/max(1.,baseline))


def render(pair,p,depth=.1,strength=.8):
    if (pair.shape!=(2,512,512,3) or pair.dtype!=np.uint8 or np.shape(p)!=(11,)
            or not np.isfinite(p).all() or not 0<=depth<=.25 or not 0<=strength<=1.):
        raise ValueError("Invalid contours")
    b,a = np.mgrid[255:370,174:338]
    result = pair.copy()
    for k,t in enumerate((-depth,depth)):
        q = pair[k]
        y = plane(q)[b,a]
        dark = model(p,a,b,t).astype('f')
        # Suppress double edges: replace the narrow band, retain the broad lighting.
        weight = np.clip(blur(dark,6.)/12.,0.,1.)
        residual = dark+y
        delta = strength*weight*(blur(residual,4.)-residual)
        result[k,b,a] = np.rint(q[b,a]+delta[...,None]).clip(0,255).astype('u1')
    return result

def supported(p,score):
    """Reject weak fits and configurations compressed to a search boundary."""
    p=np.asarray(p,float)
    if p.shape!=(11,) or not np.isfinite(p).all() or not np.isfinite(score):
        return False
    return bool(score>=.55 and 14.<p[2]<24. and abs(p[3])<4.
                and min(p[7:9])>=.5*max(p[7:9]) and min(p[7:9])>10.)

def adjust(raw,views,velocity,phases,assess):
    """Propose a depth-dependent shift; keep only fully accepted replacements."""
    plane(raw)
    if (views.shape not in ((1,512,512,3),(2,512,512,3)) or views.dtype!=np.uint8
            or len(phases)!=len(views) or not set(phases)<=set((0,1))
            or len(set(phases))!=len(phases)):
        raise ValueError('Expected distinct endpoint labels')
    p,score=estimate(raw,velocity)
    if not supported(p,score):
        return views.copy(),dict(score=score,accepted=False)
    # Constrain intrinsic shape, letting the observation set center, depth and sweep.
    p[2:7]=[19.,0.,7.,4.6,.25]
    candidates=np.empty((2,512,512,3),dtype=np.uint8)
    candidates[:]=views[0]
    candidates[list(phases)]=views
    proposal=render(candidates,p,.075)[list(phases)]
    report=assess(raw,proposal)
    ok=sorted(report['ids'])==list(range(len(views)))
    if len(views)==2:
        ok=ok and any(sorted(edge)==[0,1]for edge in report['links'])
    return (proposal if ok else views.copy()),dict(score=score,accepted=ok,diagnostics=report)

def replace_ringing(indices,motion,local):
    """Use the same unmodified periodicity limit on both proposal families."""
    from portrait_display_probes_1115 import select
    if len(motion['rows'])!=12 or len(local['rows'])!=4:
        raise ValueError('Expected motion and local banks')
    if not indices or not all(0<=j<12 for j in indices):
        return []
    rows=[motion['rows'][j] for j in indices]
    if not all(t['periodicity']>.05 for t in rows):
        return []
    ids=select(local['rows'],local['links'])
    if not ids:
        return []
    for j in ids:
        if not all(local['rows'][j]['match']>t['match'] and
                   local['rows'][j]['feature']>t['feature'] for t in rows):
            return []
    return ids