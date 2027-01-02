"""Local phase recovery with a family of accelerating shutter paths."""
import numpy as np
import cv2
from portrait_shutter_consistency_1118 import estimate


def response(v,side,accel):
    """Seven samples centered at their mean displacement, with quadratic timing."""
    if (np.shape(v)!=(2,) or not np.isfinite(v).all() or np.linalg.norm(v)>80
            or not isinstance(side,int) or not 32<=side<=512 or not -.9<=accel<=.9):
        raise ValueError('invalid trajectory')
    f = np.fft.fftfreq(side)[:,None]*v[1]+np.fft.rfftfreq(side)[None,:]*v[0]
    t = np.arange(-3,4)/7.
    path = t+accel*(t*t-np.mean(t*t))
    return np.mean([np.exp(-2j*np.pi*f*k) for k in path],axis=0)


def _kernels(proposals,side):
    # Shared velocity family. Keep a static component as an explicit possibility.
    motions = [(0.,0.)]
    for x,y,_ in proposals:
        motions.extend((s*x,s*y) for s in (.6,.8,1.,1.2))
    y,x = np.fft.fftfreq(side)[:,None],np.fft.rfftfreq(side)[None,:]
    r = np.hypot(y,x)
    radius = np.rint(side*r).astype(int)
    bins = np.maximum(np.bincount(radius.ravel()),1)
    def center(a):
        return a-(np.bincount(radius.ravel(),a.ravel())/bins)[radius]
    templates = []
    filters = []
    for v in motions:
        h = response(v,side,0.)
        h1 = response(v,side,.7)
        power = abs(h)**2
        a = center(np.log(power+.06))
        templates.append(a)
        def inverse(z):
            penalty = .032+.24*(r/.32)**4
            return z.conj()*(1+penalty)/(abs(z)**2+penalty)
        b = inverse(h1)
        filters.append([inverse(h),b,b.conj()])
    return np.array(motions),np.array(templates),np.array(filters),center,np.exp(-(r/.20)**4)*(r>.023)


def recover(raw,valid,proposals):
    if (raw.shape!=(512,512,3) or raw.dtype!=np.uint8 or valid.shape!=(512,512)
            or not np.isfinite(valid).all() or proposals.shape!=(3,3)
            or not np.isfinite(proposals).all()):
        raise ValueError('invalid observation or motion hypotheses')
    side = 128
    v,a,k,center,weight = _kernels(proposals,side)
    y = cv2.cvtColor(raw.astype('f'),cv2.COLOR_BGR2GRAY)
    taper = np.sqrt(np.outer(np.hanning(side),np.hanning(side)))
    out = np.zeros((3,512,512))
    norm = np.zeros_like(y)
    motion = []
    for top in range(0,385,64):
        for left in range(0,385,64):
            box = np.s_[top:top+side,left:left+side]
            z = y[box]
            d = (z-cv2.GaussianBlur(z,(0,0),5.))*taper
            spectrum = np.fft.rfft2(d)
            obs = center(np.log(1.+abs(spectrum)**2))
            # Fit attenuation after removing the local radial power profile.
            cost = (((obs-.65*a)**2-obs**2)*weight).sum((1,2))/weight.sum()
            probs = np.exp((cost.min()-cost)/.038)
            probs /= probs.sum()
            motion.append(v[np.argmax(probs)].tolist())
            gains = np.einsum('n,nijk->ijk',probs,k)
            changes = np.fft.irfft2((gains-1.)*spectrum,axes=(-2,-1))
            out[(slice(None),)+box] += changes*taper
            norm[box] += taper*taper
    delta = out/np.maximum(norm,.25)
    # Prioritize the actual sensor edges in regions where hypotheses disagree.
    gate = cv2.GaussianBlur((valid>=.999).astype('f'),(0,0),3.)
    residual = y-cv2.GaussianBlur(y,(0,0),1.65)
    views = []
    for strength in (.6,1.15):
        for change in delta:
            detail = change+.55*residual
            boost = gate*32*np.tanh(strength*detail/32.)
            views.append(np.rint(raw+boost[...,None]).clip(0,255).astype('u1'))
    return np.stack(views),motion


def bank(raw,valid):
    proposals = estimate(raw,valid,3)
    return recover(raw,valid,proposals)


def guided(physical,priors):
    """Blend decoder detail preferentially along sensor-supported edges."""
    if (physical.shape!=(6,512,512,3) or priors.shape!=(2,512,512,3)
            or physical.dtype!=np.uint8 or priors.dtype!=np.uint8):
        raise ValueError('invalid phase or prior images')
    def gray(z):
        return cv2.cvtColor(z.astype('f'),cv2.COLOR_BGR2GRAY)
    def blur(z,r):
        return cv2.GaussianBlur(z,(0,0),r)
    views = list(physical)+list(priors)
    for img,prior in zip(physical[4:],priors):
        a,b = gray(img),gray(prior)
        changes = []
        for small,large in ((0.,1.6),(1.6,4.),(4.,10.)):
            left,right = [(blur(x,small) if small else x)-blur(x,large) for x in (a,b)]
            pa,pb = [blur(x*x,8.) for x in (left,right)]
            alignment = blur(left*right,8.)/np.sqrt((pa+1.)*(pb+1.))
            gain = np.sqrt((pa+4.)/(pb+4.)).clip(.22,1.2)
            changes.append((gain*right-left,np.clip(alignment,0.,1.)))
        for floor in (.15,.55):
            change = sum(diff*(floor+(1.-floor)*agree) for diff,agree in changes)
            views.append(np.rint(img+change[...,None]).clip(0,255).astype('u1'))
    return np.stack(views)


def repeated_peak(pic):
    """Measure recurring narrow spectral peaks across nonadjacent face tiles."""
    if pic.shape!=(512,512,3) or pic.dtype!=np.uint8:
        raise ValueError('expected aligned face')
    y = cv2.cvtColor(pic.astype('f'),cv2.COLOR_BGR2GRAY)
    tiles = y[192:384,128:384].reshape(3,64,4,64).transpose(0,2,1,3).reshape(12,64,64)
    taper = np.outer(np.hanning(64),np.hanning(64))
    power = np.abs(np.fft.fft2((tiles-tiles.mean((1,2),keepdims=True))*taper))**2
    f = np.fft.fftfreq(64)
    band = power[:,np.hypot(f[:,None],f)>.18]
    ratio = band/(band.sum(1,keepdims=True)+1.e6)
    # At least three disjoint patches have to support the same frequency.
    return float(np.partition(ratio,-3,axis=0)[-3].max())


def screen_score(pic):
    """Also reject strong single-region peaks, even without repetition."""
    from portrait_display_probes_1115 import periodicity
    return max(repeated_peak(pic),.5*periodicity(pic))


def rank(pics,report):
    from portrait_complement_1117 import select
    if len(report['rows'])!=len(pics) or not 1<=len(pics)<=16:
        raise ValueError('invalid candidate diagnostics')
    rows = [dict(row,periodicity=screen_score(x)) for row,x in zip(report['rows'],pics)]
    return select(dict(report,rows=rows))