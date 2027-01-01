"""Transfer within-exposure displacements without borrowing another face's pixels."""
import cv2
import numpy as np

from portrait_motion_modes_1017 import deform
from portrait_covering_1046 import preserve
from portrait_exposure_replay_1038 import screen, choose
from portrait_cross_view_1046 import eligible


def gray(pic):
    if pic.shape != (512,512,3) or pic.dtype != np.uint8:
        raise ValueError('expected an aligned BGR8 face')
    return cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')


def smooth(x, sigma):
    return cv2.GaussianBlur(x, (0,0), sigma)


def regions(side):
    y,x = np.indices((side,side),dtype='f')*(512./side)
    eyes = np.exp(-.5*((y-237)/41.)**2)*np.maximum.reduce(
        [np.exp(-.5*((x-c)/50.)**2) for c in (194,318)])
    lips = np.exp(-.5*(((x-256)/69.)**2+((y-368)/35.)**2))
    return np.stack([eyes,lips])


def select(raw, anchor, library):
    """Fit an ordered four-frame path independently for paired eyes and lips."""
    if (library.ndim != 5 or library.shape[1:] != (4,32,32,2)
            or not len(library) or not np.isfinite(library).all()):
        raise ValueError('invalid trajectory bank')

    def small(pic):
        x = cv2.resize(gray(pic),(128,128),interpolation=cv2.INTER_AREA)
        return smooth(x,.55)-smooth(x,3.)
    obs, pred = small(raw), small(anchor)
    weights = regions(128)**2
    def loss(x):
        return np.sum(weights*np.minimum((obs-x)**2, 32.**2),axis=(1,2))
    initial = loss(pred)
    best = initial.copy()
    ids = [-1,-1]
    chosen = np.zeros((2,4,32,32,2),'f')
    for j, motion in enumerate(library):
        for factor in (1.,1.6):
            t = motion*factor
            t = t-np.mean(t,axis=0)
            t *= np.minimum(1.,15./np.maximum(np.linalg.norm(t,axis=-1).max(0),.01))[...,None]
            frames = [deform(pred,cv2.resize(f,(128,128))/4.) for f in t]
            cost = loss(np.mean(frames,axis=0))
            for part in (0,1):
                if cost[part] < min(best[part],initial[part]*.99):
                    best[part] = cost[part]
                    ids[part] = j
                    chosen[part] = t
    mask = regions(32)
    path = (chosen*mask[:,None,:,:,None]).sum(0)
    return path, dict(sources=ids,gain=((initial-best)/np.maximum(1.,initial)).tolist())


def render(raw, anchor, path):
    """Approximate inverse exposure, then resample the same latent face."""
    if path.shape != (4,32,32,2) or not np.isfinite(path).all():
        raise ValueError('invalid motion')
    y, center = gray(raw), gray(anchor)
    flow = [cv2.resize(f,(512,512),interpolation=cv2.INTER_CUBIC) for f in path]
    if not np.any(path):
        return np.stack([anchor]*4)
    # Only correct local frequencies where movement was supported.
    amount = np.clip(np.mean([np.linalg.norm(f,axis=-1) for f in flow],0)/2.,0.,1.)
    latent = center.copy()
    for _ in range(3):
        err = y-np.mean([deform(latent,f) for f in flow],axis=0)
        band = smooth(err,1.)-smooth(err,8.)
        update = np.mean([deform(band,-f) for f in flow],axis=0)
        latent = center + np.clip(.82*(latent-center)+.42*amount*update,-18.,18.)
    base = np.clip(anchor.astype('f')+(latent-center)[...,None],0,255)
    pics = np.stack([deform(base,f) for f in flow])
    return np.clip(np.rint(pics),0,255).astype(np.uint8)


def extend(raw, anchors, library, calibration, detect):
    from portrait_contour_969 import screen_route
    if not 1 <= len(anchors) <= 3:
        raise ValueError('expected one to three initial hypotheses')
    clean = screen_route(raw)[0]
    path, info = verified_path(clean,anchors[0],library)
    extra = preserve(raw,render(clean,anchors[0],path))
    frames = np.concatenate([anchors,extra])
    report = screen(raw,frames,calibration,detect,shape_cutoff=.16)
    # Keep every previous result. Additional views must complement all of them.
    old = list(range(len(anchors)))
    edges = set(map(tuple,report['links']))
    quality = []
    for j,row in enumerate(report['rows']):
        if j in old or not eligible(row) or not all((i,j) in edges for i in old):
            quality.append(None)
        else:
            quality.append(row['eye']+row['train'])
    report['ids'] = old + choose(quality,report['links'])
    return frames, dict(report, motion=info)

def verified_path(raw, anchor, library):
    """Measure motion in addition to defocus on both sides of each region."""
    if (library.ndim != 5 or library.shape[1:] != (4,32,32,2)
            or not len(library) or not np.isfinite(library).all()):
        raise ValueError('invalid trajectory bank')
    def band(pic):
        x = cv2.resize(gray(pic),(128,128),interpolation=cv2.INTER_AREA)
        return smooth(x,.55)-smooth(x,3.)
    y, p = band(raw), band(anchor)
    weights = regions(128)**2
    def error(x):
        e = weights*np.minimum((y-x)**2, 32.**2)
        return np.stack([e[:,:,:64].sum((1,2)),e[:,:,64:].sum((1,2))],axis=1)
    scales = (0.,.5,1.,1.5,2.,3.,4.)
    controls = [p]+[smooth(p,s) for s in scales[1:]]
    costs = np.stack([error(x) for x in controls])
    ordinary = costs.min(0)
    # Use one defocus level on both sides when synthesizing motion.
    levels = costs.sum(-1).argmin(0)
    def gains(path):
        frames = np.mean([deform(p,cv2.resize(f,(128,128))/4.) for f in path],0)
        motion = np.stack([error(smooth(frames,scales[j]) if j else frames)[part]
                           for part,j in enumerate(levels)])
        return (ordinary-motion)/np.maximum(ordinary,1.)

    best = np.full(2,.01)
    ids = [-1,-1]
    paths = np.zeros((2,4,32,32,2),'f')
    masks = regions(32)
    for j, motion in enumerate(library):
        direction = motion-motion.mean(0)
        for factor in (.6,1.,1.6):
            step = direction*factor
            step *= np.minimum(1.,15./np.maximum(np.linalg.norm(step,axis=-1).max(0),.01))[...,None]
            for part in range(2):
                path = step*masks[part][None,:,:,None]
                score = gains(path)[part].min()
                if score > best[part]:
                    paths[part],best[part],ids[part] = path,score,j
    path = paths.sum(0)
    final = gains(path)
    if not np.all((final.min(1)>.01) | (np.array(ids)<0)):
        part = int(best.argmax())
        path = paths[part]
        ids[1-part] = -1
        final = gains(path)
    return path,dict(sources=ids,smoothing_margin=final.tolist(),
                     supported=[i>=0 for i in ids],sigma=[scales[j] for j in levels])