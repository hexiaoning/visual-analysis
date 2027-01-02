"""Offline sensor-space restoration with a two-expert image deblurring graph."""
import cv2
import numpy as np


def crop(frame, matrix, scale):
    matrix = np.asarray(matrix,float)
    if matrix.shape!=(2,3) or not np.isfinite(matrix).all() or not .5<=scale<=2.:
        raise ValueError('invalid sensor transform')
    if abs(np.linalg.det(matrix[:,:2]))<1.e-6:
        raise ValueError('singular sensor transform')
    center = np.linalg.solve(matrix[:,:2],np.array([256.,280.])-matrix[:,2])
    loc = np.eye(2,3)*scale
    loc[:,2] = 127.5-scale*center
    patch = cv2.warpAffine(frame,loc,(256,256),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    back = matrix@np.vstack([cv2.invertAffineTransform(loc),[0.,0.,1.]])
    return patch,back


def experts(frame, raw, matrix, valid, run, scale=1., flip=False):
    patch,placement = crop(frame,matrix,scale)
    rgb = patch[:,:,::-1].astype('f')/255.
    x = rgb[:,::-1] if flip else rgb
    pair = run(np.ascontiguousarray(x.transpose(2,0,1)[None]))
    if pair.shape!=(1,6,256,256) or not np.isfinite(pair).all():
        raise ValueError('expected two finite RGB predictions')
    out = pair.reshape(2,3,256,256).transpose(0,2,3,1)
    if flip:
        out = out[:,:,::-1]
    edge = np.minimum(np.arange(256),np.arange(255,-1,-1))
    weight = np.minimum(1.,np.minimum.outer(edge,edge)/20.).astype('f')
    shifts = []
    for image in out:
        delta = ((image-rgb)*weight[...,None])[...,::-1]*255.
        warp = cv2.warpAffine(delta,placement,(512,512),flags=cv2.INTER_CUBIC)
        shifts.append(warp*(valid>=.999)[...,None])
    return np.stack(shifts)


def pixels(raw, delta):
    return np.rint(raw.astype('f')+delta).clip(0,255).astype('uint8')


def combine(raw, views, conservative, valid):
    """Fuse model residuals by reflected-view stability and inter-model evidence."""
    if (raw.shape!=(512,512,3) or views.shape!=(12,*raw.shape)
            or conservative.shape!=(6,*raw.shape) or valid.shape!=raw.shape[:2]
            or not np.isfinite(valid).all()):
        raise ValueError('incomplete sensor experts')
    def gray(x):
        return cv2.cvtColor(x.astype('f'),cv2.COLOR_BGR2GRAY)
    def low(a,s):
        return cv2.GaussianBlur(a,(0,0),s)
    def agree(a,b):
        numerator = cv2.blur(2*a*b,(19,19))
        denominator = cv2.blur(a*a+b*b,(19,19))+.3
        return np.clip(numerator/denominator,0.,1.)
    y = gray(raw)
    result = []
    for scale in range(3):
        offset = scale*4
        a,b = [gray(q)-y for q in conservative[scale*2:scale*2+2]]
        steady = .5*(a+b)
        for branch in (0,1):
            u,v = [gray(views[offset+branch+k])-y for k in (0,2)]
            correction = .3*low(steady,7.)
            for sigma,previous in ((1.,0.),(3.,1.),(7.,3.)):
                def band(q):
                    return (low(q,previous) if previous else q)-low(q,sigma)
                t = band(steady)
                left,right = band(u),band(v)
                center = .5*(left+right)
                reliability = agree(left,right)
                # The conservative network may leave the input almost unchanged.
                # Compare direction of the inferred edge as well as the residual.
                source = band(y)
                support = np.maximum(agree(center,t),agree(center+source,t+source))
                w = reliability*(.2+.8*support)
                correction += t+w*(center-t)
            result.append(pixels(raw,(np.clip(correction,-26,26)*(valid>=.999))[...,None]))
    return np.stack(result)


def locate(raw, first, last, valid):
    """Estimate two independent displacements per region by fitting the exposure."""
    from portrait_pose_control_1012 import WINDOWS
    def band(pic):
        y = cv2.cvtColor(pic,cv2.COLOR_BGR2GRAY).astype('f')
        return cv2.GaussianBlur(y,(0,0),1.7)-cv2.GaussianBlur(y,(0,0),7.)
    y,a,b = map(band,(raw,first,last))
    dy,dx = np.mgrid[-8:9:2,-8:9:2].reshape(2,-1)
    modes = np.stack([dx,dy],1)
    center = ((modes[:,None]+modes[None])**2).sum(2)
    speed = ((modes[:,None]-modes[None])**2).sum(2)
    result = []
    safe = cv2.erode((valid>=.999).astype('uint8'),np.ones((25,25),'uint8'))
    for u,v,w in WINDOWS:
        r,c = np.where(safe[v:v+88:3,u:u+w:3])
        if len(r)<160:
            result.append(np.zeros((2,2)))
            continue
        r,c = v+3*r,u+3*c
        target = y[r,c]
        j,k = r[None]+dy[:,None],c[None]+dx[:,None]
        # Evaluate every possible pair without building a 3-D image stack.
        left = a[j,k]-target
        right = b[j,k]-target
        cost = np.sum(left**2,1)[:,None]+np.sum(right**2,1)+2*left@right.T
        score = cost/(4*(target@target+len(r)))+.001*center+.00015*speed
        result.append(modes[list(np.unravel_index(score.argmin(),score.shape))])
    return np.stack(result).transpose(1,0,2).astype('f')


def project(pic, valid, offsets):
    if (np.shape(offsets)!=(4,2) or not np.isfinite(offsets).all()
            or np.max(np.abs(offsets))>8):
        raise ValueError('expected bounded offsets for four regions')
    y,x = np.indices((512,512),dtype='f')
    centers = ((192,236),(320,236),(256,312),(256,374))
    basis = np.stack([np.exp(-.5*(((x-u)/45)**2+((y-v)/34)**2)) for u,v in centers])
    field = np.einsum('khw,kd->hwd',basis,np.asarray(offsets,'f'))
    field /= np.maximum(.4,basis.sum(0))[...,None]
    field *= cv2.erode((valid>=.999).astype('f'),np.ones((23,23),'uint8'))[...,None]
    return cv2.remap(pic,np.stack([x,y],-1)+field,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT_101)


def reinforce(raw, group, valid):
    """Transfer signed detail only where two independent models agree."""
    def band(q):
        y = cv2.cvtColor(q,cv2.COLOR_BGR2GRAY).astype('f')
        return cv2.GaussianBlur(y,(0,0),.6)-cv2.GaussianBlur(y,(0,0),2.4)
    if group.shape!=(15,512,512,3) or valid.shape!=(512,512) or raw.shape!=group.shape[1:]:
        raise ValueError('expected a complete bank')
    a,b,c = [np.median([band(q)for q in group[k:k+3]],0)for k in (0,3,6)]
    common = np.median([a,b,c],0)
    def agreement(x,y):
        return np.clip(cv2.blur(2*x*y,(17,17))/(cv2.blur(x*x+y*y,(17,17))+.5),0.,1.)
    gate = np.maximum(agreement(a,c),agreement(b,c))
    out = []
    for i in (2,5,6,7,9,10,12,14):
        detail = band(group[i])
        supported = gate*agreement(detail,common)
        change = .65*supported*common
        out.append(pixels(group[i],(change*(valid>=.999))[...,None]))
    return np.stack(out)


def unstable(raw, candidate):
    """Reject local color blow-ups, including small repeated clipped patterns."""
    if raw.shape!=(512,512,3) or candidate.shape!=raw.shape or candidate.dtype!=np.uint8:
        raise ValueError('expected two aligned byte images')
    delta = candidate.astype('f')-raw
    chroma = np.ptp(delta,axis=2)
    extreme = (chroma>45.) | (np.max(abs(delta),axis=2)>100.)
    fraction = cv2.resize(extreme.astype('f'),(16,16),interpolation=cv2.INTER_AREA)
    return bool(fraction.max()>.20 or extreme.mean()>.025)


def safe_bank(raw, first, second, valid):
    """Discard an entire scale if an expert or its reflection is corrupted."""
    rejected = []
    for s in range(3):
        group = [*first[4*s:4*s+4],*second[2*s:2*s+2]]
        if any(unstable(raw,q) for q in group):
            rejected.append(s)
    fused = combine(raw,first,second,valid)
    result = []
    for j,q in enumerate(fused):
        if j//2 not in rejected and not unstable(raw,q):
            result.append((j,q))
    return result,rejected


def choose(raw, pics, rows, valid):
    """Compare both banks against observed contours without privileging new detail."""
    from portrait_decoder_agreement_1108 import local_scores
    if len(rows)!=len(pics):
        raise ValueError('missing screen rows')
    scores = []
    for j,(q,r) in enumerate(zip(pics,rows)):
        if not r['clear'] or min(r['eye'],r['train'])<.55 or r['detector']<.32 or unstable(raw,q):
            continue
        x = local_scores(raw,q,valid)
        scores.append((float(x.min()+x.mean()+r['eye']+r['train']),j))
    return [max(scores)[1]] if scores else []