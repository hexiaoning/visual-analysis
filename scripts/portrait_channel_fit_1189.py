"""Single-crop photometric normalization with alternative paired eye-line alignments."""
import cv2
import numpy as np


def check(pic):
    if pic.shape != (512,512,3) or pic.dtype != np.uint8:
        raise ValueError('Expected one aligned BGR8 crop')


def levels(pic):
    """Use robust channel ranges to retain dark-region structure without clipping."""
    check(pic)
    x = cv2.GaussianBlur(pic.astype('f'),(0,0),2.4)
    lo,hi = np.percentile(x[216:382,154:358],(4,96),axis=(0,1))
    # Lower weight for nearly constant channels.
    span = np.maximum(hi-lo,25.)
    weights = (hi-lo)/span
    weights /= max(1.,weights.sum())
    a = np.clip((x-lo)/span,0,1)
    v = np.sqrt(.05+a)@weights
    v = (v-.22)/.805
    dark = 60.+138.*v
    pale = 103.+82.*v
    # Reduce high-contrast overlaid texture outside the inner feature area.
    y = np.arange(512,dtype='f')[:,None]
    alpha = np.clip((220-y)/55.,0.,1.)
    outs = []
    for t in (dark,pale):
        light = t+alpha*(cv2.GaussianBlur(t,(0,0),12.)-t)
        color = (x-x.mean(-1,keepdims=True))*.09
        outs.append(np.rint(np.clip(light[...,None]+color+[0,4,14],0,255)).astype('u1'))
    return np.stack(outs)


def offsets(pic):
    """Find an alternative valley only when supported across both eye windows."""
    check(pic)
    a = cv2.GaussianBlur(pic.astype('f'),(0,0),3.)
    curves = []
    for x in (192,320):
        p = a[:,x-27:x+27].mean(1)
        span = np.maximum(np.ptp(p[214:291],axis=0),15.)
        curves.append(((p-p[214:291].mean(0))/span).mean(1))
    p = np.stack(curves)
    options = []
    for y in range(254,282):
        depth = np.minimum(p[:,y-11],p[:,y+11])-p[:,y]
        if depth.min()>.055:
            options.append((float(depth.min()),y))
    return [0,max(options)[1]-240] if options else [0]


def warp(pic, shift, inverse=False):
    check(pic)
    if not 0 <= shift <= 42:
        raise ValueError('Unsupported eye shift')
    # Map the tested eye line to 240, leave the mouth fixed, then undo after decoding.
    src = [0,160,240+shift,371,511]
    dst = [0,160,240,371,511]
    if inverse:
        src,dst = dst,src
    y,x = np.indices(pic.shape[:2],dtype='f')
    return cv2.remap(pic,x,np.interp(y,dst,src).astype('f'),cv2.INTER_CUBIC)


def generate(pic,decode):
    bank = levels(pic)
    shifts = offsets(pic)
    return np.stack([warp(decode(warp(x,d)),d,True) for d in shifts for x in bank]),shifts

def eyelid(pic):
    """Score paired dark arcs against competing texture on the cheeks."""
    check(pic)
    y = cv2.cvtColor(pic,cv2.COLOR_BGR2GRAY).astype('f')
    s = cv2.GaussianBlur(y,(0,0),1.)
    texture = s-cv2.GaussianBlur(y,(0,0),3.)
    noise = np.median(np.abs(texture[277:343,136:376]))
    cols = np.arange(-26,27)
    heights = np.arange(218,261)[:,None,None]
    # Trace upper lid with either tilt and one of three curvatures.
    arcs = np.stack([np.rint(t*cols+k*(cols/26.)**2).astype(int)
                     for t in (-.25,-.125,0,.125,.25) for k in (0,4,8)])
    scores = []
    for center in (193,319):
        best = 0.
        for dx in (-12,0,12):
            x = center+dx+cols
            v = heights+arcs
            edge = s[v-4,x]-s[v,x]
            line = np.minimum(edge,60.).mean(2)
            continuous = (edge>5.).mean(2)
            best = max(best,float((line*continuous).max()))
        scores.append(best)
    return dict(arcs=scores,texture=float(noise),quality=float(min(scores)/(noise+2.)))

def iris(pic):
    """Test for a compact dark centre flanked by two brighter patches in each eye."""
    check(pic)
    y = cv2.cvtColor(pic,cv2.COLOR_BGR2GRAY).astype('f')
    s = cv2.GaussianBlur(y,(0,0),2.2)
    scores = []
    for center in (193,319):
        v,u = np.mgrid[226:256,center-19:center+20]
        radius = np.arange(12,23,2)[:,None,None]
        left = s[v,u-radius]
        right = s[v,u+radius]
        contrast = np.minimum(left,right)-s[v,u]
        top = s[v-13,u]-s[v,u]
        bottom = s[v+13,u]-s[v,u]
        scores.append(float(np.maximum(0,np.minimum(contrast,(top+bottom)*.5)).max()))
    return scores

def soften(pic):
    """Attenuate a broad horizontal shadow while keeping within-row contrasts."""
    check(pic)
    y = cv2.cvtColor(pic,cv2.COLOR_BGR2GRAY).astype('f')
    rows,cols = np.indices(y.shape,dtype='f')
    wide = cv2.GaussianBlur(y,(0,0),21.,sigmaY=3.)
    base = cv2.GaussianBlur(wide,(0,0),1.,sigmaY=19.)
    eye = np.exp(-.5*((rows-246)/32.)**2)
    sides = np.maximum(*(np.exp(-.5*((cols-x)/41.)**2) for x in (193,319)))
    delta = (base-wide)*eye*sides
    return np.rint(np.clip(pic.astype('f')+delta[...,None],0,255)).astype('u1')

def dark_cast(pic):
    check(pic)
    roi = cv2.GaussianBlur(pic,(0,0),3.)[211:372,151:361]
    med = np.median(roi,axis=(0,1))
    return bool(np.median(med)<90 and med.max()>1.65*max(med.min(),12))


def shortlist(report):
    """Only compare arc strength among otherwise eligible proposals."""
    from portrait_display_probes_1115 import select
    rows = [dict(row) for row in report['rows']]
    eligible = [q for q in rows if select([q],[])]
    if not eligible:
        return []
    best = max(q['quality'] for q in eligible)
    for q in rows:
        if q['quality'] < .75*best:
            q['clear'] = False
    return select(rows,report['links'])


def propose(pic,decode):
    from portrait_contour_969 import screen_route
    from portrait_camera_979 import condition
    if not dark_cast(pic):
        return np.stack([decode(condition(screen_route(pic)[0], False))])
    bank = levels(pic)
    return np.stack([decode(x) for x in (*bank,*map(soften,bank))])