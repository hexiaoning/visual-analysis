"""Learn coherent exposure endpoints ordered by the face's depth-weighted motion."""
import cv2
import numpy as np


def blur(x, s):
    return cv2.GaussianBlur(x, (0, 0), s)


def basis(y, loc):
    """Combine local derivative responses with a coarse facial coordinate basis."""
    v, u = loc
    x, z = (u-256)/128., (v-290)/128.
    bump = np.exp(-2.*x*x-2.*z*z)
    eye = np.exp(-9.*(z+.42)**2)
    pos = np.stack([np.ones_like(x), x, z, x*z, bump, eye, x*x, z*z], 1).astype('f')
    bands = []
    levels = [y] + [blur(y, s) for s in (1.2, 3., 7., 15.)]
    for a, b in zip(levels, levels[1:]):
        bands.append((a-b)[loc])
    for s, b in zip((1.2, 3., 7., 15.), levels[1:]):
        for j, k in ((1,0),(0,1),(2,0),(0,2),(1,1)):
            q = cv2.Sobel(b,-1,j,k,scale=s**(j+k)/(8 if j+k==1 else 4))
            bands.append(q[loc])
    detail = np.stack(bands, 1)
    energy = np.stack([np.sqrt(blur((b-a)**2, 8.)[loc]+1.)
                       for a,b in zip(levels,levels[1:])], 1)
    ratios = np.log(energy[:,1:]/energy[:,:-1]).clip(-2.,2.)
    features = np.concatenate([pos, ratios], 1)
    return (features[:,:,None]*detail[:,None,:]).reshape(len(v),-1)


def ordered(frames, valid):
    if frames.shape != (5,512,512) or valid.shape != (512,512):
        raise ValueError('expected observation and four references')
    y = frames[0].astype('f')
    v,u = np.indices(y.shape, dtype='f')
    # Remove common translation from approximate rotational flow.
    r = ((u-256)/105.)**2+((v-290)/120.)**2
    weight = np.exp(-r)*valid
    depth = np.exp(-1.9*r)
    depth -= (depth*weight).sum()/max(weight.sum(),1.)
    refs = frames[1:].astype('f')
    mean = blur(refs.mean(0), 4.)
    delta = np.stack([blur(t,4.)-mean for t in refs])
    out = [refs.mean(0)-y]
    for axis in (0,1):
        g = cv2.Sobel(mean, -1, axis, 1-axis, scale=.125)
        scores = (delta*(weight*depth*g)).sum((1,2))
        seq = refs[np.argsort(scores,kind='stable')]
        out.append(.5*(seq[-1]-seq[0]))
    return np.stack(out, axis=-1)


def fit(examples):
    gram = None
    for i,(frames,valid) in enumerate(examples):
        loc = np.where(cv2.erode(valid,np.ones((19,19),'uint8'))>.99)
        v,u = loc
        ok = (v>=134)&(v<446)&(u>=96)&(u<416)
        idx = np.flatnonzero(ok)[i%23::23]
        if not len(idx):
            continue
        loc = v[idx],u[idx]
        a = basis(frames[0].astype('f'),loc)
        b = ordered(frames,valid)[loc]
        x = np.concatenate([a,b],1).astype('d')
        h = x.T@x
        gram = h if gram is None else gram+h
    if gram is None:
        raise ValueError('no training pixels')
    g = gram[:-3,:-3]
    return np.linalg.solve(g+np.diag(.025*g.diagonal()+1.),gram[:-3,-3:]).astype('f')


def endpoints(raw, weights):
    if raw.shape != (512,512,3) or raw.dtype != np.uint8:
        raise ValueError('expected a single aligned BGR8 face')
    if weights.shape != (264,3) or not np.isfinite(weights).all():
        raise ValueError('invalid weights')
    y = cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY).astype('f')
    region = np.zeros(y.shape,'f')
    region[140:440,98:414] = 1.
    a = blur(region, 14.)
    loc = np.where(a>.015)
    delta = np.zeros((*y.shape,3),'f')
    delta[loc] = basis(y,loc)@weights
    center, pitch, yaw = cv2.split(delta)
    base = raw.astype('f')+np.clip(a*center,-25.,25.)[...,None]
    def image(t):
        return np.clip(np.rint(base+np.clip(a*t,-40.,40.)[...,None]),0,255).astype('uint8')
    return np.stack([image(t) for t in (pitch,-pitch,yaw,-yaw)])

def generate(raw, weights, decode):
    from portrait_camera_979 import condition, screen_route
    from portrait_covering_1046 import preserve
    from portrait_phase_injection_1049 import transfer, protect_features
    clean = screen_route(raw)[0]
    pics = endpoints(clean,weights)
    def power(j):
        a,b = pics[j:j+2].astype('f')
        return np.mean((a-b)[185:398,135:377]**2)
    axis = max((0,2), key=power)
    out = []
    for p in pics[axis:axis+2]:
        guide = decode(condition(p,False))
        a,b = p.astype('f'),guide.astype('f')
        boost,innovation = transfer(a,b)
        soft = a+.28*blur(b-a,3.)+(.75*boost+.28*innovation)[...,None]
        t = np.clip(np.rint(soft),0,255).astype('uint8')
        mixed = protect_features(guide,np.stack([t]*6))
        out.extend([p,mixed[1],guide])
    return preserve(raw,np.stack(out)),axis


def moments(frames, valid, i):
    """Summarize one video's example without retaining pixels in the model."""
    v,u = np.where(cv2.erode(valid,np.ones((19,19),'uint8'))>.99)
    idx = np.flatnonzero((v>=134)&(v<446)&(u>=96)&(u<416))[i%31::31]
    if not len(idx):
        raise ValueError('no training pixels')
    loc = v[idx], u[idx]
    a = basis(frames[0].astype('f'),loc)
    b = .5*(frames[1].astype('f')-frames[4].astype('f'))[loc]
    x = np.column_stack([a,b]).astype('d')
    return x.T@x/max(float(b@b),len(b)*4.)


def mixture(stats, count=6, iterations=10):
    """Alternate assigning signed exposure differences and fitting regressors."""
    h = np.asarray(stats, 'd')
    if (h.ndim != 3 or h.shape[1:] != (265,265) or not np.isfinite(h).all()
            or not 1 <= count <= len(h) or iterations < 1):
        raise ValueError('invalid training statistics')
    a = h[:,:-1,:-1]
    b = h[:,:-1,-1]
    # Initialize with directions far apart even after reversing time.
    q = b/np.maximum(1.e-6,np.linalg.norm(b,axis=1,keepdims=True))
    affinity = np.abs(q@q.T)
    ids = [int(affinity.sum(0).argmax())]
    while len(ids)<count:
        d = affinity[ids].max(0)
        d[ids] = np.inf
        ids.append(int(d.argmin()))
    labels = affinity[:,ids].argmax(1)
    signs = np.where((q@q[ids].T)[np.arange(len(q)),labels]<0.,-1.,1.)
    for _ in range(iterations):
        models = []
        for k in range(count):
            matched = labels==k
            if not matched.any():
                matched[ids[k]] = True
            gram = a[matched].sum(0)
            rhs = (b[matched]*signs[matched,None]).sum(0)
            models.append(np.linalg.solve(gram+np.diag(.10*gram.diagonal()+.015),rhs))
        w = np.stack(models,axis=1)
        corr = b@w
        loss = np.sum((a@w)*w,axis=1)-2*np.abs(corr)
        labels = loss.argmin(1)
        signs = np.where(corr[np.arange(len(q)),labels]<0.,-1.,1.)
    return w.astype('f')


def propose_motion(raw, w):
    """Apply all learned endpoint directions to the same observation."""
    if w.ndim!=2 or w.shape[0]!=264 or not np.isfinite(w).all() or not w.shape[1]:
        raise ValueError('expected motion experts')
    y = cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY).astype('f')
    region = np.zeros(y.shape,'f')
    region[145:437,105:407] = 1.
    mask = blur(region,12.)
    loc = np.where(mask>.02)
    fields = np.zeros((w.shape[1],512,512),'f')
    fields[:,loc[0],loc[1]] = (basis(y,loc)@w).T
    fields = np.clip(fields,-32.,32.)*mask
    return fields


def alternatives(raw, pics, weights):
    from portrait_camera_979 import screen_route
    from portrait_covering_1046 import preserve
    if pics.shape != (6,512,512,3) or pics.dtype != np.uint8:
        raise ValueError('expected two triples')
    fields = propose_motion(screen_route(raw)[0], weights)
    center = .5*(pics[1].astype('f')+pics[4].astype('f'))
    out = []
    for f in fields:
        for sign in (-1.,1.):
            x = center+sign*f[...,None]
            out.append(np.clip(np.rint(x),0,255).astype('uint8'))
    return preserve(raw,np.stack(out))


def represented(pairs, compatible, ids):
    """Require different matches for both ends of each pair of target appearances."""
    chosen = set(ids)
    return [(u,v) for u,v in pairs
            if any(i != j for i in chosen.intersection(compatible[u])
                   for j in chosen.intersection(compatible[v]))]


def representatives(rec):
    """Maximize represented diversity among mutually distinct eligible proposals."""
    from itertools import combinations
    from portrait_cross_view_1046 import eligible
    rows = rec['rows']
    if not 1 <= len(rows) <= 16:
        raise ValueError('expected one to sixteen candidates')
    valid = [i for i,t in enumerate(rows) if eligible(t)]
    edges = {tuple(sorted(pair)) for pair in rec['links']}
    if any(i not in valid or j not in valid or i>=j for i,j in edges):
        raise ValueError('invalid links')
    # Non-distinct views can stand in for one another only as a proxy.
    same = {u:[v for v in valid if tuple(sorted((u,v))) not in edges] for u in valid}
    def score(ids):
        return (len(represented(edges,same,ids)),
                sum(rows[i]['eye']+rows[i]['train'] for i in ids))
    for n in range(len(valid),0,-1):
        cliques = [ids for ids in combinations(valid,n)
                   if all(edge in edges for edge in combinations(ids,2))]
        if cliques:
            return list(max(cliques,key=score))
    return []