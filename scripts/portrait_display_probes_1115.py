"""Display-photo conditioning for offline portrait candidates."""
import cv2
import numpy as np


def gray(a):
    return cv2.cvtColor(a.astype('f'),cv2.COLOR_BGR2GRAY)


def smooth(a,s):
    return cv2.GaussianBlur(a,(0,0),s)


def byte(x):
    return np.rint(x).clip(0,255).astype('uint8')


def prepare(frame, matrix):
    """Antialias before face rotation to limit screen-grid aliasing."""
    mat = np.asarray(matrix,float)
    if (mat.shape!=(2,3) or not np.isfinite(mat).all() or
            abs(np.linalg.det(mat[:,:2]))<1.e-6 or frame.dtype!=np.uint8):
        raise ValueError('invalid image or alignment')
    q = smooth(frame.astype('f'),1.45)
    return cv2.warpAffine(q,mat,(512,512),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)


def condition(base, variant):
    if base.shape!=(512,512,3) or not np.isfinite(base).all() or variant not in range(4):
        raise ValueError('invalid display probe')
    y = gray(base)
    # Positive small spikes may be reflective eyewear or glare. Always
    # include the unmodified interpretation alongside highlight compression.
    if variant in (1,3):
        low = smooth(y,12.)
        excess = np.maximum(y-low-12.,0.)
        y = y-.9*excess
    roi = y[205:400,156:356]
    lo,hi = np.percentile(roi,[3,97])
    if variant in (2,3):
        low = smooth(y,23.)
        local = y-low
        strength = np.sqrt(smooth(local**2,23.)+64.)
        luminance = 137.+.56*(low-np.median(roi))+38.*np.tanh(local/strength)
    else:
        gain = np.clip(128./max(hi-lo,1.),.72,2.6)
        luminance = 137.+gain*(y-np.median(roi))
    saturation = (.45,.22,.08,0.)[variant]
    return byte(luminance[...,None]+saturation*(base-gray(base)[...,None]))


def transform(pic, variant, inverse=False):
    scales = (1.,1.04,.96,1.)
    angles = (0.,-3.,3.,0.)
    flip = variant in (1,3)
    mat = cv2.getRotationMatrix2D((255.5,278.),angles[variant],scales[variant])
    if inverse:
        mat = cv2.invertAffineTransform(mat)
        if flip:
            pic = cv2.flip(pic,1)
    out = cv2.warpAffine(pic,mat,(512,512),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT_101)
    return cv2.flip(out,1) if flip and not inverse else out


def compress(base, mode):
    """Resample luminance at several plausible camera resolutions."""
    if mode not in range(6):
        raise ValueError('invalid scale')
    size = (96,74,58,48,40,32)[mode]
    y = gray(base)
    med = cv2.medianBlur(byte(y),31).astype('f')
    # Compress isolated bright impulses. Do not infer content behind them.
    positive = np.maximum(y-med,0.)
    if mode%2:
        y = y-positive+8.*np.tanh(positive/8.)
    low = smooth(y,42.)
    area = y[206:410,160:352]
    gain = np.clip(40./max(np.std(area),10.),.48,1.8)
    target = 138.+102.*np.tanh((y-np.median(area)-.20*(low-np.median(low[206:410,160:352])))*gain/102.)
    chroma = base-gray(base)[...,None]
    out = target[...,None]+.26*chroma
    small = cv2.resize(out,(size,size),interpolation=cv2.INTER_AREA)
    return byte(cv2.resize(small,(512,512),interpolation=cv2.INTER_CUBIC))


def glare_probe(base, level):
    """Condition the generator without relying on saturated compact highlights."""
    if level not in (0,1,2):
        raise ValueError('invalid probe level')
    y = gray(base)
    size = (27,43,57)[level]
    shape = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(size,size))
    peaks = y-cv2.morphologyEx(y,cv2.MORPH_OPEN,shape)
    # Interpolate from nearby non-peak pixels only as an alternative input.
    alpha = smooth(np.clip((peaks-8.)/15.,0.,1.),2.)
    clean = 1.-alpha
    local = smooth(y*clean,13.)/np.maximum(smooth(clean,13.),.02)
    y = (1.-alpha)*y+alpha*local
    roi = y[194:394,138:374]
    pivot = np.median(roi)
    gain = np.clip(32./max(8.,np.std(roi)),.7,1.8)
    lum = 143.+95.*np.tanh(gain*(y-pivot)/95.)
    amount = (.5,.25,.08)[level]
    rgb = lum[...,None]+amount*(base-gray(base)[...,None])
    return byte(smooth(rgb,2.+level))


def replay(base, pic):
    """Compare at a single blur width for the whole face, without per-part warps."""
    from portrait_pose_control_1012 import WINDOWS
    target = smooth(gray(base),3.)
    def features(y):
        delta = y-smooth(y,15.)
        return [delta[v:v+88,u:u+w] for u,v,w in WINDOWS]
    def corr(x,y):
        x,y = x-x.mean(),y-y.mean()
        return float(np.sum(x*y)/np.sqrt(np.sum(x*x)*np.sum(y*y)+1.))
    observed = features(target)
    results = []
    for radius in (3.,5.,7.,10.,14.):
        restored = smooth(gray(pic),radius)
        scores = [corr(x,y) for x,y in zip(observed,features(restored))]
        value = .65*np.mean(scores)+.35*min(scores)
        results.append((float(value),radius,scores))
    return max(results)


def clarity(pic,calibration):
    from portrait_reference_gate_1031 import features
    mid,axis = calibration
    return float((features(pic)-mid)@axis)


def channels(base, mode):
    """Change channel weights before local tone compression."""
    if mode not in range(4):
        raise ValueError('invalid channel probe')
    active = ((.1,.1,.8),(.35,.6,.05),(.05,.8,.15),(.15,.35,.5))[mode]
    y = base@np.float32(active)
    # Keep large gradients but reduce narrow streaks typical of rephotographed displays.
    y = smooth(y,2.3)
    anchor = smooth(y,22.)
    y = anchor+27.*np.tanh((y-anchor)/27.)
    if mode>=2:
        y = np.minimum(y,smooth(y,17.)+9.)
    region = y[210:400,162:350]
    lo,hi = np.percentile(region,[3,97])
    lum = 144.+96.*np.tanh((y-.5*(lo+hi))/max(30.,.7*(hi-lo)))
    chroma = base-gray(base)[...,None]
    return byte(lum[...,None]+.18*chroma)


def inside(base,pic):
    """Correlate four narrow facial regions without using the outline or hair."""
    def signal(im):
        y = smooth(gray(im),4.)
        return y-smooth(y,8.)
    x,y = signal(base),signal(pic)
    scores = []
    for u,v in ((192,240),(320,240),(256,309),(256,372)):
        roi = np.s_[v-22:v+22,u-28:u+28]
        a,b = x[roi],y[roi]
        scores.append(float(np.sum(a*b)/np.sqrt(np.sum(a*a)*np.sum(b*b)+1.)))
    return scores


def select(rows,links):
    """Prioritize a supported anchor. Additional views must differ from every survivor."""
    scores = {}
    for j,r in enumerate(rows):
        values = [r[k] for k in ('detector','feature','eye','train','raw_eye',
                                 'raw_other','match','clarity','periodicity')]
        if (len(r['inner'])!=4 or not np.isfinite(values+r['inner']).all()
                or r['periodicity']>.05 or not r['clear'] or r['detector']<.32 or r['feature']<.4
                or min(r['eye'],r['train'],r['raw_eye'],r['raw_other'])<.55
                or min(r['inner'])<.60 or r['match']<.74):
            continue
        scores[j] = (.35*r['match']+.25*np.mean(r['inner'])+
                     .20*r['feature']+.10*r['detector']+
                     .10*np.tanh(r['clarity']/2))
    if not scores:
        return []
    best = max(scores,key=scores.get)
    accepted = [best]
    edges = {tuple(sorted((j,k))) for j,k in links}
    for j in sorted(scores,key=scores.get,reverse=True):
        if scores[j]<scores[best]-.115:
            break
        if j!=best and all(tuple(sorted((j,k))) in edges for k in accepted):
            accepted.append(j)
    return accepted


def assess(raw,base,pics,cal,detect,vectors):
    """The scores are image diagnostics only. No identity labels are inferred."""
    from portrait_exposure_replay_1038 import screen
    from portrait_echo_1008 import fit
    from portrait_shape_veto_1043 import distance,layout
    if len(pics)>16 or not len(pics):
        raise ValueError('expected up to 16 proposals')
    clean = byte(base)
    info = screen(clean,pics,cal,detect,shape_cutoff=.16)
    f = vectors(np.concatenate([pics,clean[None]]))
    similarity = f@f.T
    rows = info['rows']
    for j,(r,q) in enumerate(zip(rows,pics)):
        score,sigma,regions = replay(clean,q)
        check = fit(raw,q)
        r.update(periodicity=periodicity(q),match=score,radius=sigma,parts=regions,clarity=clarity(q,cal),
                 inner=inside(clean,q),feature=float(similarity[j,-1]),
                 raw_eye=check['eye'],raw_other=check['train'])
    # Test the spatial layout of the inner features independently of high frequencies.
    maps = [layout(q)for q in pics]
    links = [(j,k)for j,k in info['links'] if distance(maps[j],maps[k])>.20]
    return dict(rows=rows,links=links,ids=select(rows,links))



def periodicity(pic):
    y = gray(pic)[192:384,128:384]
    tiles = np.lib.stride_tricks.sliding_window_view(y,(64,64))[::32,::32]
    win = np.hanning(64)
    power = np.abs(np.fft.fft2((tiles-tiles.mean(axis=(-2,-1),keepdims=True))*np.outer(win,win)))**2
    f = np.fft.fftfreq(64)
    band = power[...,np.hypot(f[:,None],f)>.18]
    return float(np.max(band.max(axis=-1)/(band.sum(axis=-1)+1.e6)))


def generate(frame,matrix,render,cal,detect,vectors):
    """Render 16 probes from one screen capture, then apply pairwise rejection."""
    from portrait_supported_crop import supported_crop
    from portrait_camera_979 import condition as legacy, screen_route
    base = prepare(frame,matrix)
    raw,_ = supported_crop(frame,matrix)
    pics = [transform(render(transform(condition(base,j),j)),j,True) for j in range(4)]
    pics.append(render(legacy(screen_route(raw)[0],False)))
    for fn,indices in ((compress,range(6)),(glare_probe,range(3)),(channels,(0,2))):
        for j in indices:
            x = fn(base,j)
            out = render(cv2.flip(x,1) if j%2 else x)
            pics.append(cv2.flip(out,1) if j%2 else out)
    result = assess(raw,base,np.stack(pics),cal,detect,vectors)
    return [pics[j] for j in result['ids']],result