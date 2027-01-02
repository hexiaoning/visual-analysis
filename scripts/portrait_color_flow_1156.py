"""Tree inference of per-cell motions from an uncorrected portrait and one observation."""
import cv2
import numpy as np
from portrait_flow_lattice_1154 import Family

SHIFTS = np.array([(x,y) for y in range(-8,9,2) for x in range(-8,9,2)],'f')


def evidence(obs,prior,color):
    if (obs.shape!=(32,32,3) or prior.shape!=(512,512,3)
            or obs.dtype!=np.uint8 or prior.dtype!=np.uint8):
        raise ValueError("expected 32px thumbnail and uncorrected 512px BGR8 prior")
    # Exact means before rounding for all 81 offsets. Remove slowly varying decoder bias.
    means = cv2.boxFilter(prior,cv2.CV_32F,(16,16))
    bias = obs.astype('f')-means[8::16,8::16]
    trend = cv2.GaussianBlur(bias,(0,0),1.45)
    y,x = np.indices((18,20))
    u,v = SHIFTS.astype(int).T
    bank = means[(16*y.ravel()+168)[:,None]+v,(16*x.ravel()+104)[:,None]+u]
    target = (obs-trend)[10:28,6:26].reshape(-1,1,3)
    error = bank-target
    light = error@np.float32([.114,.587,.299])
    channels = [light/5.]
    if color:
        channels += [(error[:,:,2]-error[:,:,1])/4.,(error[:,:,0]-error[:,:,1])/5.]
    return np.stack(channels,-1)


def tree(vertical):
    """Rooted comb covering every cell, with long edges following one axis."""
    edges = []
    def node(i,j):
        return j*20+i if vertical else i*20+j
    h,w = (20,18) if vertical else (18,20)
    for i in range(h):
        if i:
            edges.append((node(i-1,w//2),node(i,w//2)))
        for j in range(w//2-1,-1,-1):
            edges.append((node(i,j+1),node(i,j)))
        for j in range(w//2+1,w):
            edges.append((node(i,j-1),node(i,j)))
    return edges


def solve(errors, shifts, edges, seeds=(), *, moments=False):
    """Return the exact minimum and conditional samples for the specified tree energy."""
    n,k,c = errors.shape
    if (shifts.shape!=(k,2) or not c or not np.isfinite(errors).all()
            or not np.isfinite(shifts).all() or n<2 or len(edges)!=n-1):
        raise ValueError("invalid evidence")
    root = edges[0][0]
    seen = {root}
    for p,q in edges:
        if p not in seen or q in seen or not (0<=p<n and 0<=q<n):
            raise ValueError("expected a topological spanning tree")
        seen.add(q)
    unary = np.log1p((errors**2).sum(-1))+.035*(shifts**2).sum(-1)
    delta = shifts[:,None]-shifts[None,:]
    smooth = 1.6*np.log1p((delta**2).sum(-1)/10)
    cost = unary.copy()
    free = unary.copy()
    links = {}
    for p,q in reversed(edges):
        diff = errors[p,:,None,:]-errors[q,None,:,:]
        joint = smooth+.75*np.log1p((diff**2).sum(-1))
        score = joint+cost[q]
        cost[p] += score.min(1)
        heat = joint+free[q]
        floor = heat.min(1)
        prob = np.exp(floor[:,None]-heat)
        total = prob.sum(1)
        free[p] += floor-np.log(total)
        links[q] = (score.argmin(1),np.cumsum(prob/total[:,None],axis=1))
    if moments:
        marginal = np.empty_like(free,dtype=float)
        w = np.exp(free[root].min()-free[root]).astype(float)
        marginal[root] = w/w.sum()
        for p,q in edges:
            cdf = links[q][1]
            conditional = np.diff(cdf,axis=1,prepend=0.)
            marginal[q] = marginal[p]@conditional
            marginal[q] /= marginal[q].sum()
        return marginal
    result = []
    for seed in (None,*seeds):
        idx = np.empty(n,int)
        if seed is None:
            idx[root] = cost[root].argmin()
        else:
            rng = np.random.default_rng(seed)
            weights = np.exp(free[root].min()-free[root]).astype(float)
            idx[root] = rng.choice(k,p=weights/weights.sum())
        for p,q in edges:
            best,cdf = links[q]
            idx[q] = best[idx[p]] if seed is None else min(k-1,np.searchsorted(cdf[idx[p]],rng.random()))
        result.append(shifts[idx])
    return np.stack(result)


def candidates(obs,prior):
    f = Family(obs,prior)
    yield f.base
    for color in (False,True):
        errors = evidence(obs,prior,color)
        a = solve(errors,SHIFTS,tree(False),(156,) if color else ())
        b = solve(errors,SHIFTS,tree(True),(157,) if color else ())
        modes = [(a[0]+b[0])*.5]
        if color:
            modes.extend([a[1],b[1]])
        for mode in modes:
            param = np.zeros((18,20,3),'int8')
            param[:,:,:2] = (2*mode).reshape(18,20,2)
            yield f.render(param,lock_background=True)


def conservative(obs, prior):
    """Average ambiguous positions and attenuate disagreements between the two trees."""
    f = Family(obs,prior)
    e = evidence(obs,prior,True)
    a,b = [solve(e,SHIFTS,tree(v),moments=True) for v in (False,True)]
    mean = .5*(a+b)@SHIFTS
    agree = np.sqrt(a*b).sum(1,keepdims=True)
    for gain in (.5,1.):
        param = np.zeros((18,20,3),'int8')
        param[:,:,:2] = np.rint(2*gain*agree**2*mean).reshape(18,20,2)
        yield f.render(param,lock_background=True)