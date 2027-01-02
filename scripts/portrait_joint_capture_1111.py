"""Joint local appearance and motion estimates for a single exposure."""
import cv2
import numpy as np
from portrait_expression_transport_1109 import endpoints, search
from portrait_patch_vote_1110 import render
from portrait_exposure_replay_1038 import choose


def decompose(raw, pair, valid):
    """Return a common photometric residual without averaging the endpoints."""
    if (raw.shape!=(512,512,3) or raw.dtype!=np.uint8 or pair.shape!=(2,*raw.shape)
            or pair.dtype!=np.uint8 or valid.shape!=raw.shape[:2] or not np.isfinite(valid).all()):
        raise ValueError('invalid exposure')
    error = raw.astype('f')-pair.mean(0,dtype='f')
    mask = cv2.erode((valid>=.999).astype('f'),np.ones((25,25),'uint8'))
    low = cv2.GaussianBlur(error,(0,0),5.)
    middle = cv2.GaussianBlur(error,(0,0),1.8)-low
    correction = (.7*low+.35*middle)*mask[...,None]
    return np.clip(np.rint(pair+correction),0,255).astype('uint8')


def propose(raw, center, valid, model):
    if center.shape!=(4,512,512,3):
        raise ValueError('need four donors')
    high = render(raw,center,valid,model)[-4:]
    proposals = list(center)
    movements = []
    for j,k in ((0,3),(1,2)):
        modes,loss = search(raw,center[j],center[k],valid)
        movements.append(modes[loss.argmin()])
    for t in (.42,.65,.88):
        for (j,k),p in zip(((0,3),(1,2)),movements):
            pair = np.stack(endpoints(high[j],high[k],p*t))
            proposals.extend(decompose(raw,pair,valid))
    return np.stack(proposals),np.stack(movements)


def select(screen, anchor):
    """Keep the evidence-selected center. Require separate sources for alternatives."""
    if len(screen['rows'])!=16 or not 0<=anchor<4:
        raise ValueError('invalid screen')
    order = [0,1,2,3]+[0,3,1,2]*3
    def value(i):
        r = screen['rows'][i]
        if r['clear'] and min(r['train'],r['eye'])>=.55 and r['detector']>=.32:
            return float(r['eye']+r['train'])
        return None
    scores = [value(i) for i in range(16)]
    if scores[anchor] is None:
        return choose(scores,screen['links'])
    # Do not substitute two extreme motion estimates for a reliable central view.
    links = [(a,b) for a,b in screen['links'] if a==anchor and order[b]!=anchor
             and scores[b] is not None and scores[b]>=scores[a]-.035]
    return choose([s if i==anchor or any(i==b for _,b in links) else None
                   for i,s in enumerate(scores)],links)


def asymmetric(raw, center, valid, model, movements):
    """Allow unequal distance to exposure center on either side of a motion."""
    if np.shape(movements)!=(2,6) or not np.isfinite(movements).all():
        raise ValueError('expected two head motion vectors')
    high = render(raw,center,valid,model)[-4:]
    proposals = list(center)
    for left,right in ((.5,1.),(1.,.5),(.75,.75)):
        for (j,k),p in zip(((0,3),(1,2)),np.asarray(movements,'f')):
            a = endpoints(high[j],high[k],p*left)[0]
            b = endpoints(high[j],high[k],p*right)[1]
            # Longer dwell at the endpoint closest to the observed center.
            avg = (right*a.astype('f')+left*b.astype('f'))/(left+right)
            residual = cv2.GaussianBlur(raw.astype('f')-avg,(0,0),9.)
            correction = .45*residual*(valid>=.999)[...,None]
            proposals.extend([np.clip(np.rint(q+correction),0,255).astype('uint8')
                              for q in (a,b)])
    return np.stack(proposals)


def cross_pairs(raw, pools, screens):
    """Compare opposite directions of a shared trajectory across dwell models."""
    from portrait_aligned_novelty_1020 import distinct
    from portrait_retain_anchor import distinct_views
    from portrait_shape_veto_1043 import layout,distance
    if len(pools)!=2 or any(p.shape!=(16,512,512,3)for p in pools):
        raise ValueError('two complete banks required')
    pics = np.concatenate(pools)
    rows = screens[0]['rows']+screens[1]['rows']
    def quality(j):
        r = rows[j]
        if not r['clear'] or r['detector']<.32 or min(r['train'],r['eye'])<.55:
            return None
        return min(r['train'],r['eye'])
    dd = distinct_views(pics,raw)
    accepted = []
    for a in range(4,16):
        for b in range(20,32):
            if a%4 != (b%4 ^ 1):
                continue
            x,y = quality(a),quality(b)
            if x is None or y is None:
                continue
            if not dd(a,b) or not distinct(pics[a],pics[b]):
                continue
            if distance(layout(pics[a]),layout(pics[b]))<.16:
                continue
            accepted.append((float(x+y),a,b-16))
    return sorted(accepted,reverse=True)


def replay_cost(raw, a, b):
    """Estimate exposure weights on interleaved strips and score held-out gradients."""
    def vector(pic):
        gray = cv2.cvtColor(pic.astype('f'),cv2.COLOR_BGR2GRAY)
        g = cv2.GaussianBlur(gray,(0,0),2.)
        return (g-cv2.GaussianBlur(gray,(0,0),7.))[182:414,132:380]
    target,first,last = map(vector,(raw,a,b))
    x,y = first-last,target-last
    fit = np.arange(len(x))%8<4
    weight = np.clip(np.sum(x[fit]*y[fit])/(np.sum(x[fit]**2)+1.e-6),.25,.75)
    return float(np.mean(np.abs(y[~fit]-weight*x[~fit]))),float(weight)


def trajectory_rank(raw, center, valid, ranks):
    """Select a motion family by improvement over its stationary reconstruction."""
    gains = []
    for j,k in ((0,3),(1,2)):
        _,loss = search(raw,center[j],center[k],valid)
        gains.append(float((loss[0]-loss.min())/loss[0]))
    # A movement common to a donor pair is estimated before individual
    # time samples are rendered. Use prediction error to order times.
    return sorted(ranks,key=lambda r:(-gains[r[2]%4//2],r[0])),gains


def prefer_pair(clear, gains, pair_error, center_error):
    """Experimental development rule. A poor single fit alone is insufficient."""
    if (np.shape(gains)!=(2,) or not np.isfinite([*gains,pair_error,center_error]).all()
            or min(*gains,pair_error,center_error)<0):
        raise ValueError('expected finite nonnegative gains and errors')
    low,high = sorted(gains)
    return bool(not clear and high>1.1*low and pair_error<center_error)