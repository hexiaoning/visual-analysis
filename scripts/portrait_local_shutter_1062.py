"""Enumerate independent local orders of a two-state portrait exposure."""
import cv2
import numpy as np


def drift(y, center):
    """Find a repeated high-frequency pattern up to a sign."""
    x = y - cv2.GaussianBlur(y,(0,0),1.25)
    x /= np.sqrt(1. + cv2.GaussianBlur(x*x,(0,0),4.))
    patch = x[center-32:center+32,152:360]
    search = x[center-64:center+64,120:392]
    corr = cv2.matchTemplate(search,patch,cv2.TM_CCORR_NORMED)
    corr = .5*(corr+corr[::-1,::-1])
    score = corr - cv2.GaussianBlur(corr,(0,0),3.)
    v,u = np.indices(score.shape)-32
    score[(np.hypot(v,u)<7) | (np.hypot(v,u)>30)] = -2.
    _,strength,_,(i,j) = cv2.minMaxLoc(score)
    dx,dy = i-32,j-32
    other = (np.hypot(u-dx,v-dy)>4) & (np.hypot(u+dx,v+dy)>4)
    # A screen lattice has several strong, non-equivalent offsets.
    prominence = strength - max(0.,float(score[other].max()))
    return dx,dy,float(prominence)


def component(pic, center, motion, *, damp=False):
    """Regularized inverse for the signed half-difference of translated exposures."""
    dx,dy,confidence = motion
    if confidence < .15:
        return np.zeros_like(pic,dtype=np.int16)
    y0 = center-120
    block = pic[y0:y0+240].astype('f')
    angle = 2*np.pi*(np.fft.fftfreq(240)[:,None]*dy + np.fft.fftfreq(512)*dx)
    kernel = -.5j*np.sin(angle)/(.5+.5*np.cos(angle)+.035)
    # Average the two Nyquist representatives so real inputs stay real.
    kernel = .5*(kernel+kernel[(-np.arange(240))%240][:,(-np.arange(512))%512].conj())
    spec = np.fft.fft2(block,axes=(0,1))
    change = np.fft.ifft2(spec*kernel[...,None],axes=(0,1)).real
    if damp:
        # Suppress propagated copies of strong edges in otherwise smooth regions.
        def energy(z):
            y = z.mean(2).astype('f')
            diff = y-cv2.GaussianBlur(y,(0,0),2.)
            return cv2.GaussianBlur(diff*diff,(0,0),3.)
        ratio = np.sqrt((energy(block)+1)/(energy(change)+1))
        weight = cv2.GaussianBlur(np.clip(ratio,0.,1.),(0,0),2.)
        change *= weight[...,None]
    v,u = np.indices(block.shape[:2])
    radius = np.maximum(abs(v-120)/66.,abs(u-256)/158.)
    mask = np.clip((1-radius)*3.,0,1)
    mask *= mask*(3-2*mask)
    capacity = np.minimum(block,255-block)
    out = np.zeros_like(pic,dtype=np.int16)
    out[y0:y0+240] = np.clip(np.rint(change*mask[...,None]),-capacity,capacity)
    return out


def hypotheses(obs, *, local=False, damp=False, motion_sigma=0.):
    if obs.shape != (512,512,3) or obs.dtype != np.uint8:
        raise ValueError("expected 512px BGR8")
    gray = cv2.cvtColor(obs,cv2.COLOR_BGR2GRAY).astype('f')
    if not np.isfinite(motion_sigma) or not 0 <= motion_sigma <= 2:
        raise ValueError("unsupported motion scale")
    if motion_sigma:
        gray = cv2.GaussianBlur(gray,(0,0),motion_sigma)
    centers = (238,370)
    motions = [drift(gray,c) for c in centers]
    parts = [localized(obs,c,d) if local else component(obs,c,d,damp=damp)
             for c,d in zip(centers,motions)]
    variants = [obs.astype(np.int16)]
    for part in parts:
        if part.any():
            variants = [x + sign*part for sign in (1,-1) for x in variants]
    return np.stack(variants).astype('uint8'),motions


def localized(pic, center, motion):
    """Damped bidirectional inverse with shifts tapering near stationary regions."""
    dx,dy,confidence = motion
    if confidence < .15:
        return np.zeros_like(pic,dtype=np.int16)
    v,u = np.indices((144,512),dtype='f')
    radius = np.maximum(abs(v-72)/70.,abs(u-256)/(168. if center<300 else 148.))
    w = np.clip((1.-radius)*2.4,0.,1.)
    w = w*w*(3-2*w)
    block = pic[center-72:center+72].astype('f')
    def solve(sign):
        coords = np.stack([u+sign*w*dx,v+sign*w*dy],-1)
        x = block
        for _ in range(12):
            shifted = cv2.remap(x,coords,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
            x = x + .88*(2*block-shifted-x)
        return x
    step = .5*(solve(1)-solve(-1))
    room = np.minimum(block,255-block)
    delta = np.zeros_like(pic,dtype=np.int16)
    step[(v+center-72 >= 304) if center < 300 else (v+center-72 < 304)] = 0
    delta[center-72:center+72] = np.clip(np.rint(step),-room,room)
    return delta


def select_variants(obs, bank, record):
    """One changed zone can be significant; require paired replay and visible change."""
    from portrait_shape_veto_1043 import distance,layout
    from portrait_scale_residual import REGIONS
    from portrait_equal_exposure import expose
    from portrait_exposure_replay_1038 import choose
    if len(bank) not in (1,2,4) or len(bank)!=len(record['rows']):
        raise ValueError('expected one complete local family')
    if any(not np.array_equal(expose(x,y),obs) for x,y in zip(bank,bank[::-1])):
        raise ValueError('invalid endpoint replay')
    values, links = [], []
    maps = [layout(x) for x in bank]
    for j,row in enumerate(record['rows']):
        ok = row['clear'] and row['detector']>=.32 and min(row['eye'],row['train'])>=.55
        values.append(row['eye']+row['train'] if ok else None)
        for i in range(j):
            # Check a two-dimensional layout change, even if only one
            # region moves. Require a substantial direct change in that same area.
            for k,(u,v) in enumerate(REGIONS):
                a,b = [np.repeat(m[k:k+1],4,axis=0) for m in (maps[i],maps[j])]
                if distance(a,b) <= .28:
                    continue
                patch = bank[[i,j],v-32:v+32,u-46:u+46].astype('f')
                if np.mean(np.abs(patch[0]-patch[1]))>=10:
                    links.append((i,j))
                    break
    return choose(values,links)