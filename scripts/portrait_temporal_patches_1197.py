"""Learn appearance quantiles from separate, registered exposure bursts."""
import cv2
import numpy as np
from portrait_contour_budget_1191 import plane,blur


def patches(y,rows,cols):
    """Two spatial scales and a local contrast shared by all four predictions."""
    low = blur(y,10.)
    scale = np.sqrt(blur((y-low)**2,9.)+6.)[rows,cols,None]
    columns = []
    for z,step in ((y-blur(y,2.5),2),(blur(y,1.3)-low,5)):
        for i in range(-3,4):
            for j in range(-3,4):
                columns.append(z[rows+i*step,cols+j*step])
    return np.stack(columns,1)/scale,scale,low[rows,cols,None]


def ordering(raw,frames):
    """Training only. Rank local horizontal displacement, not target brightness."""
    y = plane(raw).astype('u1')
    if frames.shape!=(4,512,512,3) or frames.dtype!=np.uint8:
        raise ValueError('Expected four aligned physical captures')
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    maps = []
    for pic in frames:
        motion = dis.calc(y,plane(pic).astype('u1'),None)
        dx = cv2.resize(motion[:,:,0],(32,32),interpolation=cv2.INTER_AREA)
        maps.append(cv2.resize(blur(dx,1.25),(512,512),interpolation=cv2.INTER_CUBIC))
    return np.stack(maps,-1)


def examples(raw,frames,valid,ordered=True):
    if valid.shape!=(512,512) or valid.dtype!=bool:
        raise ValueError('Expected a joint support mask')
    y = plane(raw)
    offsets = ordering(raw,frames)
    mask = cv2.erode(valid.astype('u1'),np.ones((37,37),'u1'))
    roi = np.zeros_like(mask)
    roi[158:438:2,100:412:2] = 1
    rows,cols = np.where(mask & roi)
    if len(rows)<500:
        raise ValueError('Insufficient training support')
    x,scale,low = patches(y,rows,cols)
    t = np.stack([plane(f)[rows,cols] for f in frames],1)
    if ordered:
        order = np.argsort(offsets[rows,cols],axis=1)
        t = np.take_along_axis(t,order,axis=1)
    target = (t-low)/scale
    # A reflected crop reverses the local temporal ordering along the x axis.
    aug = x.reshape(-1,2,7,7)[:,:,:,::-1].reshape(x.shape)
    return np.vstack([x,aug]),np.vstack([target,target[:,::-1] if ordered else target])


def train(data,steps=1800,seed=1197):
    rng = np.random.default_rng(seed)
    x,y = map(np.vstack,zip(*data))
    if x.shape!=(len(y),98) or y.shape!=(len(x),4) or not len(x):
        raise ValueError('Expected local descriptors and four targets')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Nonfinite training data')
    params = []
    for a,b in ((98,128),(128,64),(64,4)):
        params.extend([rng.standard_normal((a,b),dtype='f')*np.float32((1./a)**.5),
                       np.zeros(b,'f')])
    m,v = [[np.zeros_like(p) for p in params] for _ in range(2)]
    for step in range(steps):
        j = rng.integers(len(x),size=384)
        a,b,c,d,e,f = params
        h = np.maximum(x[j]@a+b,0.)
        t = np.maximum(h@c+d,0.)
        err = (t@e+f-y[j]).clip(-2.,2.)/len(j)
        dt = (err@e.T)*(t>0)
        dh = (dt@c.T)*(h>0)
        gradients = (x[j].T@dh,dh.sum(0),h.T@dt,dt.sum(0),t.T@err,err.sum(0))
        rate = .001*(1.-.85*step/steps)
        for p,u,w,g in zip(params,m,v,gradients):
            u *= .9
            u += .1*g
            w *= .999
            w += .001*g*g
            p -= rate*u/(np.sqrt(w)+1.e-7)
    return params


def predict(raw,params):
    """Return four views. A local displacement rank is not a global timestamp."""
    y = plane(raw)
    a,b,c,d,e,f = params
    rows,cols = np.mgrid[80:480,40:472]
    x,scale,low = patches(y,rows.ravel(),cols.ravel())
    def run(x):
        return np.maximum(np.maximum(x@a+b,0.)@c+d,0.)@e+f
    flip = x.reshape(-1,2,7,7)[:,:,:,::-1].reshape(x.shape)
    z = .5*(run(x)+run(flip)[:,::-1])
    delta = (z*scale+low).reshape(*rows.shape,4)-y[rows,cols,None]
    taper = np.clip(np.minimum.reduce([rows-80,479-rows,cols-40,471-cols])/38.,0,1)
    result = []
    for v in np.moveaxis(delta,-1,0):
        q = raw.copy()
        q[rows,cols] = np.rint(raw[rows,cols]+(v*taper)[...,None]).clip(0,255).astype('u1')
        result.append(q)
    return np.stack(result)

def reinforce(raw,views):
    """Transport observed fine frequencies with the inferred displacement."""
    y = plane(raw)
    if views.shape!=(4,512,512,3) or views.dtype!=np.uint8:
        raise ValueError('Expected four local ranks')
    center = np.mean([plane(q) for q in views],axis=0)
    coarse = blur(center,1.35)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    row,col = np.indices(y.shape,dtype='f')
    observed = y-blur(y,1.5)
    out = []
    for j in (0,3,1,2):
        q = plane(views[j])
        flow = dis.calc(q.astype('u1'),center.astype('u1'),None)
        flow = blur(flow,6.).clip(-5.,5.)
        a = cv2.remap(observed,col+flow[...,0],row+flow[...,1],cv2.INTER_CUBIC,
                      borderMode=cv2.BORDER_REFLECT101)
        b = q-blur(q,1.5)
        mid = blur(q,1.5)-blur(q,6.)
        agreement = blur(a*b,5.)/np.sqrt((blur(a*a,5.)+.15)*(blur(b*b,5.)+.15))
        detail = (1.4-.6*agreement)*a+.9*b
        phase = blur(q,1.35)-coarse
        delta = detail-b+.4*mid+.7*phase
        out.append(np.clip(np.rint(views[j]+delta[...,None]),0,255).astype('u1'))
    return np.stack(out)

def bracket(endpoints,local,weight=.3):
    """Associate motion extremes by the signed contrast change within the face."""
    if (endpoints.shape!=(2,512,512,3) or local.shape!=(4,512,512,3)
            or endpoints.dtype!=np.uint8 or local.dtype!=np.uint8
            or not 0. <= weight <= .5):
        raise ValueError('Expected two endpoints and four local ranks')
    def change(pair):
        d = plane(pair[0])-plane(pair[1])
        return (blur(d,1.6)-blur(d,10.))[190:418,128:384]
    signed = np.sum(change(endpoints)*change(local))
    guide = local[:2] if signed>=0 else local[1::-1]
    return np.rint(endpoints.astype('f')*(1.-weight)+guide*weight).clip(0,255).astype('u1')

def shared(endpoints,local,weight=.3):
    """Fit a common correction while preserving the difference between endpoints."""
    guide = bracket(endpoints,local,weight)
    delta = (guide.astype('f')-endpoints).mean(0)
    return np.rint(endpoints+delta).clip(0,255).astype('u1')

def spectral(endpoints,local,weight=.3,sigma=3.):
    """Retain broad differences between views and correct shorter wavelengths."""
    if not .5<=sigma<=12.:
        raise ValueError('Invalid scale')
    correction = bracket(endpoints,local,weight).astype('f')-endpoints
    delta = np.stack([v-blur(v,sigma) for v in correction])
    return np.rint(endpoints+delta).clip(0,255).astype('u1')

def refine(raw,params,endpoints,assess):
    """Refine an already accepted pair, reverting if either view or novelty fails."""
    if endpoints.shape!=(2,512,512,3) or endpoints.dtype!=np.uint8:
        raise ValueError('Expected a previously accepted pair')
    local = reinforce(raw,predict(raw,params))
    proposal = spectral(endpoints,local,.25,1.)
    report = assess(raw,proposal)
    both = sorted(report['ids'])==[0,1] and any(sorted(edge)==[0,1] for edge in report['links'])
    return (proposal if both else endpoints.copy()),both

def prefer_local(pair_report,local_report):
    """Abstain from the endpoint pair if both views lose substantial input evidence."""
    from portrait_display_probes_1115 import select
    if len(pair_report['rows'])!=2 or len(local_report['rows'])!=4:
        raise ValueError('Expected two endpoint and four local diagnostics')
    def merit(row):
        return (.35*row['match']+.25*np.mean(row['inner'])+.20*row['feature']
                +.10*row['detector']+.10*np.tanh(row['clarity']/2))
    ids = select(local_report['rows'],local_report['links'])
    if not ids:
        return []
    best = local_report['rows'][ids[0]]
    limit = max(merit(t) for t in pair_report['rows'])
    if (merit(best)>limit+.05 and
            all(best['match']>t['match'] and best['feature']>t['feature']
                for t in pair_report['rows'])):
        return ids
    return []