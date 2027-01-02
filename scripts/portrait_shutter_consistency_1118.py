"""Single-capture shutter hypotheses and a reference-only translation control."""
import cv2
import numpy as np


def offsets(frames):
    """Track adjacent short exposures. For validation only, never for synthesis."""
    from portrait_motion_inverse import offset,structural_band
    if frames.shape!=(7,512,512,3) or frames.dtype!=np.uint8:
        raise ValueError('expected seven short exposures')
    bands = list(map(structural_band,frames))
    steps = [offset(a,b) for a,b in zip(bands,bands[1:])]
    path = np.vstack(([0.,0.],np.cumsum(steps,0)))
    return path-path.mean(0)


def spectrum(raw,valid):
    """Whiten the face spectrum at fixed radius before looking for repeated edges."""
    if (raw.shape!=(512,512,3) or raw.dtype!=np.uint8 or
            valid.shape!=raw.shape[:2] or not np.isfinite(valid).all()):
        raise ValueError('expected supported BGR8')
    y = cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY).astype('f')
    high = y-cv2.GaussianBlur(y,(0,0),4.)
    strength = np.sqrt(cv2.GaussianBlur(high**2,(0,0),8.)+1.)
    taper = cv2.GaussianBlur((valid>=.999).astype('f'),(0,0),6.)
    z = high/strength*taper
    n = 160
    window = np.outer(np.hanning(n),np.hanning(n))
    blocks = np.stack([z[v:v+n,u:u+n] for v in (136,200,264) for u in (104,176,248)])
    p = np.abs(np.fft.fft2(blocks*window))**2
    return np.mean(np.log(p+1.),axis=0)


def estimate(raw,valid,count=4):
    """An averaged seven-tap shutter suppresses power along regularly spaced lines."""
    if not 1<=count<=8:
        raise ValueError('invalid count')
    p = spectrum(raw,valid)
    n = len(p)
    # Remove smooth scene power without suppressing narrow dips in frequency.
    def center(z):
        a = np.fft.fftshift(z).astype('f')
        return np.fft.ifftshift(a-cv2.GaussianBlur(a,(0,0),3.))
    whitened = center(p)
    # Sample along the hypothesized motion axis and decay across it.
    out = []
    widths = np.arange(4.,53.,1.)
    t = np.arange(-60,61,dtype='f')
    phase = widths[:,None]*t/n
    taps = (1.+2.*sum(np.cos(2*np.pi*phase*k/7)for k in (1,2,3)))/7.
    templates = np.log(.018+taps*taps)
    templates -= cv2.GaussianBlur(templates,(0,1),3.)
    for angle in np.arange(60)*np.pi/60:
        u,v = float(np.cos(angle)),float(np.sin(angle))
        grid = np.arange(-38,39,dtype='f')[:,None]
        line = cv2.remap(whitened,t*u-grid*v,t*v+grid*u,cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_WRAP)
        rad = np.hypot(grid,t)
        weight = np.clip((rad-4.)/7.,0.,1.)*np.exp(-(rad/40.)**4)
        profiles = weight.sum(0)
        scores = (templates@(line*weight).sum(0))/np.sqrt((templates**2)@profiles+1.)
        out.extend((float(s),float(w*u),float(w*v)) for w,s in zip(widths,scores))
    kept = []
    for score,x,y in sorted(out,reverse=True):
        if all(min(np.hypot(x-a,y-b),np.hypot(x+a,y+b))>max(2.,.18*np.hypot(a,b))
               for a,b,_ in kept):
            kept.append([x,y,score])
            if len(kept)==count:
                break
    return np.array(kept)


def track(frames):
    """Validation only. Keep one rigid displacement per frame without warping parts."""
    if frames.shape!=(7,512,512,3) or frames.dtype!=np.uint8:
        raise ValueError('expected seven short exposures')
    y,x = np.mgrid[194:409:8,136:377:8]
    points = np.stack([x,y],-1).reshape(-1,1,2).astype('f')
    steps = []
    gray = [cv2.cvtColor(q,cv2.COLOR_BGR2GRAY) for q in frames]
    for a,b in zip(gray,gray[1:]):
        opts = dict(winSize=(27,27),maxLevel=2,minEigThreshold=.00004)
        pos,ok,_ = cv2.calcOpticalFlowPyrLK(a,b,points,None,**opts)
        rev,both,_ = cv2.calcOpticalFlowPyrLK(b,a,pos,None,**opts)
        valid = (ok & both).ravel()>0
        valid &= np.linalg.norm((rev-points)[:,0],axis=1)<.6
        if valid.sum()<15:
            raise ValueError('insufficient tracks')
        steps.append(np.median((pos-points)[valid,0],axis=0))
    path = np.vstack(([0.,0.],np.cumsum(steps,axis=0)))
    return path-path.mean(0)


def transfer(shape,v):
    x = np.fft.rfftfreq(shape[1])[None,:]
    y = np.fft.fftfreq(shape[0])[:,None]
    phase = 2*np.pi*(x*v[0]+y*v[1])/7.
    return (1+2*(np.cos(phase)+np.cos(phase*2)+np.cos(phase*3)))/7.


def fit_motion(raw,anchor,valid,proposals):
    """Select shutter duration by forward projecting a neural prior at several scales."""
    if (raw.shape!=(512,512,3) or anchor.shape!=raw.shape or valid.shape!=raw.shape[:2]
            or proposals.shape!=(4,3) or not np.isfinite(proposals).all()):
        raise ValueError('invalid shutter inputs')
    y = cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY).astype('f')
    z = cv2.cvtColor(anchor,cv2.COLOR_BGR2GRAY).astype('f')
    # Linearizing compensation at zero velocity is ill-conditioned.
    # Sample a bank of actual forward kernels instead.
    v,u = np.indices((128,128),dtype='f')
    def plane(a):
        return cv2.resize(cv2.GaussianBlur(a,(0,0),1.1),(128,128),interpolation=cv2.INTER_AREA)
    y,z = plane(y),plane(z)
    weight = np.exp(-.5*(((v-74)/23)**4+((u-64)/29)**4))*plane(valid.astype('f'))
    results = []
    for vx,vy,score in proposals:
        for t in (.25,.5,.75,1.,1.2):
            x,h = float(vx*t),float(vy*t)
            pred = sum(cv2.remap(z,u+x*k/28.,v+h*k/28.,cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REFLECT101)for k in range(-3,4))/7.
            error = float((weight*np.sqrt(1.+(pred-y)**2)).sum()/max(weight.sum(),1.))
            results.append((error,x,h))
    return np.asarray(sorted(results))


def recover(raw,anchor,valid,velocity,regularization=.05):
    """Solve for a sharp face under small uncertainty in velocity and exposure length."""
    if (raw.shape!=(512,512,3) or raw.dtype!=np.uint8 or anchor.shape!=raw.shape
            or anchor.dtype!=raw.dtype or valid.shape!=raw.shape[:2] or
            not np.isfinite(valid).all() or np.shape(velocity)!=(2,) or
            not np.isfinite(velocity).all() or np.linalg.norm(velocity)>80.
            or not .005<=regularization<=1.):
        raise ValueError('invalid capture')
    v = np.asarray(velocity,float)
    def plane(q):
        return np.pad(cv2.cvtColor(q,cv2.COLOR_BGR2GRAY).astype('f'),48,mode='reflect')
    y,z = plane(raw),plane(anchor)
    a,b = np.fft.rfft2(y),np.fft.rfft2(z)
    kernels = np.stack([transfer(y.shape,v*t)for t in (.92,1.,1.08)])
    mean = kernels.mean(0)
    correction = mean*(a-mean*b)/(np.mean(kernels**2,axis=0)+regularization)
    delta = np.fft.irfft2(correction,s=y.shape)[48:-48,48:-48]
    mask = cv2.GaussianBlur((valid>=.999).astype('f'),(0,0),4.)*(valid>=.999)
    return np.rint(anchor+mask[...,None]*32.*np.tanh(delta[...,None]/32.)).clip(0,255).astype('uint8')


def bank(raw,valid,experts):
    if experts.shape!=(4,512,512,3) or experts.dtype!=np.uint8:
        raise ValueError('expected two native experts and reflections')
    anchor = np.rint(.5*(experts[0].astype('f')+experts[2])).astype('uint8')
    modes = estimate(raw,valid)
    fitted = fit_motion(raw,anchor,valid,modes)
    velocities = [fitted[0,1:],*modes[:,:2]]
    pics = [anchor]
    for v in velocities:
        pics.extend(recover(raw,anchor,valid,v,s) for s in (.024,.12))
    return np.stack(pics),modes,fitted


def guided(raw,valid,proposals,render):
    """Independent appearance priors from measured pixels and a motion-compensated view."""
    if (raw.shape!=(512,512,3) or valid.shape!=raw.shape[:2] or
            proposals.shape!=(11,*raw.shape) or proposals.dtype!=np.uint8
            or raw.dtype!=np.uint8 or not np.isfinite(valid).all()):
        raise ValueError('invalid guided inputs')
    def gray(a):
        return cv2.cvtColor(a.astype('f'),cv2.COLOR_BGR2GRAY)
    def smooth(a,s):
        return cv2.GaussianBlur(a,(0,0),s)
    def byte(a):
        return np.rint(a).clip(0,255).astype('uint8')
    # Use the median only to condition the generator. Neither route needs
    # agreement with individual ghost edges from a single inverse kernel.
    neutral = np.median(proposals[2::2],axis=0).astype('f')
    strong = np.median(proposals[1::2],axis=0).astype('f')
    neutral = .6*neutral+.4*raw
    alt = smooth(.55*strong+.45*neutral,1.25)
    y = gray(raw)
    guide = gray(neutral)
    valid = (valid>=.999)[...,None]
    pics = []
    for k,source in enumerate((raw,byte(alt))):
        q = render(cv2.flip(source,1) if k else source)
        if k:
            q = cv2.flip(q,1)
        if q.shape!=raw.shape or q.dtype!=np.uint8:
            raise ValueError('invalid render')
        z = gray(q)
        # Preserve stable measured contours, transfer sharp transitions only
        # where their direction and strength are plausible for the observation.
        def grad(a):
            g = smooth(a,2.)
            return np.stack([cv2.Sobel(g,-1,j,1-j,scale=.125) for j in (0,1)],2)
        def dot(a,b):
            return cv2.boxFilter((a*b).sum(2),-1,(23,23))
        u,v = grad(guide),grad(z)
        score = dot(u,v)/np.sqrt((dot(u,u)+.08)*(dot(v,v)+.08))
        trust = np.sqrt(np.clip(score,0.,1.))
        donor = z-smooth(z,5.)
        observed = guide-smooth(guide,5.)
        target = donor*np.clip(np.sqrt((smooth(observed**2,9.)+9.)/
                                        (smooth(donor**2,9.)+9.)),.45,1.3)
        lit = z+smooth(y-z,20.)
        pics.append(q)
        for gain in (.35,.7,1.):
            weight = gain*(.5+.5*trust)
            lum = guide+weight*(target-observed)+gain*.42*smooth(lit-guide,5.)
            color = raw.astype('f')+.28*gain*(q.astype('f')-raw)
            adjusted = byte(color+(lum-gray(color))[...,None])
            pics.append(np.where(valid,adjusted,raw))
    return np.stack(pics)


def constrain(raw,valid,prior,velocity):
    """Correct supported bands of a sharp hypothesis using a forward exposure model."""
    if (raw.shape!=(512,512,3) or prior.shape!=raw.shape or raw.dtype!=np.uint8
            or prior.dtype!=np.uint8 or valid.shape!=raw.shape[:2] or not np.isfinite(valid).all()
            or np.shape(velocity)!=(2,) or not np.isfinite(velocity).all()
            or np.linalg.norm(velocity)>80.):
        raise ValueError('invalid aligned exposure')
    def gray(q):
        return cv2.cvtColor(q.astype('f'),cv2.COLOR_BGR2GRAY)
    def plane(y):
        return np.pad(y,48,mode='reflect')
    y,z = gray(raw),gray(prior)
    v = np.asarray(velocity,float)
    shape = plane(y).shape
    # Integrate over uncertainties in speed and transverse displacement.
    def otf(scale):
        return transfer(shape,v*scale)
    kernels = np.stack([otf(s) for s in (.8,.9,1.,1.1,1.2)])
    h = kernels.mean(0)
    r = np.hypot(np.fft.fftfreq(shape[0])[:,None],np.fft.rfftfreq(shape[1]))
    zf = np.fft.rfft2(plane(z))
    # Preserve unsupported high frequencies as hypotheses. Penalize changes
    # near unstable spectral zeros and limit ringing around bright highlights.
    residual = np.fft.rfft2(plane(y))-zf*h
    precision = h/(np.mean(kernels*kernels,0)+.015+(r/.16)**4)
    shift = np.fft.irfft2(residual*precision,s=shape)[48:-48,48:-48].astype('f')
    low = cv2.GaussianBlur(y-z,(0,0),12.)
    mask = cv2.GaussianBlur((valid>=.999).astype('f'),(0,0),6.)*(valid>=.999)
    delta = low+22.*np.tanh((shift-low)/22.)
    tint = raw.astype('f')-prior
    tint = cv2.GaussianBlur(tint-gray(tint)[...,None],(0,0),5.)
    candidate = prior+mask[...,None]*(delta[...,None]+.72*tint)
    return np.rint(candidate).clip(0,255).astype('uint8')


def consistent_bank(raw,valid,pics,modes,fit):
    if (pics.shape!=(8,512,512,3) or modes.shape!=(4,3) or fit.shape!=(20,3)
            or not np.isfinite(fit).all() or not np.isfinite(modes).all()):
        raise ValueError('invalid velocity family')
    motions = [fit[0,1:],*modes[:,:2],np.zeros(2)]
    return np.stack([constrain(raw,valid,pics[k],v) for k in (0,4) for v in motions])