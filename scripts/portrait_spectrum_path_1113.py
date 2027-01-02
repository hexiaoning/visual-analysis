"""Single-image shutter path inference on the sensor grid."""
import cv2
import numpy as np

POINTS = np.float32([[192,236],[320,236],[256,312],[256,374]])
N = 80


def locations(matrix):
    mat = np.asarray(matrix,float)
    if mat.shape!=(2,3) or not np.isfinite(mat).all() or abs(np.linalg.det(mat[:,:2]))<1.e-6:
        raise ValueError('invalid alignment')
    return (POINTS-mat[:,2])@np.linalg.inv(mat[:,:2]).T


def spectra(y, points):
    """Unit-contrast local periodograms with a smooth analysis window."""
    if y.ndim!=2 or y.dtype!=np.uint8 or not np.isfinite(points).all():
        raise ValueError('expected sensor luminance')
    w = np.outer(np.hanning(N),np.hanning(N)).astype('f')
    out = []
    for x,v in points:
        q = cv2.getRectSubPix(y.astype('f'),(N,N),(float(x),float(v)))
        q -= cv2.GaussianBlur(q,(0,0),6.)
        power = np.abs(np.fft.rfft2(q*w))**2/(w*w).sum()
        out.append(power)
    return np.stack(out)


def frequencies(n):
    return np.fft.rfftfreq(n)[None,:],np.fft.fftfreq(n)[:,None]


def prior(samples):
    x,y = frequencies(N)
    r = np.hypot(x,y)
    zones = np.rint(r*N).astype(int)
    power = np.asarray(samples,float)
    if power.ndim!=3 or power.shape[1:]!=r.shape or len(power)<4 or not np.isfinite(power).all():
        raise ValueError('invalid training spectra')
    norm = np.mean(power[:,(r>.035)&(r<.1)],1)
    scaled = power/np.maximum(norm[:,None,None],1.e-6)
    profile = np.array([np.median(scaled[:,zones==k]) for k in range(zones.max()+1)])
    return np.maximum(profile[zones],1.e-7)


def hypotheses():
    angles = np.arange(24)*np.pi/24
    dirs = np.column_stack((np.cos(angles),np.sin(angles)))
    return np.vstack(([0.,0.],(np.arange(2.,17.)[:,None,None]*dirs).reshape(-1,2)))


def estimate(power, reference):
    """Integrate contrast out of a robust frequency-domain likelihood."""
    x,y = frequencies(N)
    valid = (np.hypot(x,y)>.04)&(np.hypot(x,y)<.36)
    if reference.shape!=valid.shape or np.min(reference)<=0 or not np.isfinite(reference).all():
        raise ValueError('expected positive radial reference')
    modes = hypotheses()
    ux,uy = np.broadcast_arrays(x,y)
    phase = modes@np.stack([ux[valid],uy[valid]])
    transfer = np.sinc(phase)**2
    envelope = .015+(.0025*np.sum(modes*modes,1)[:,None])
    # The analysis window and sensor noise soften ideal shutter zeros.
    transfer = (transfer+np.minimum(envelope,.15))/(1+np.minimum(envelope,.15))
    z = np.log(power[:,valid]+1.e-4)-np.log(reference[valid])
    h = np.log(transfer)
    # Remove broad spectral tilt and angular bias shared by many natural edges.
    a,b = ux[valid],uy[valid]
    basis = np.stack([a*0+1,np.log(a*a+b*b),a*a-b*b,a*b],1)
    def project(q):
        return q-(q@basis)@np.linalg.pinv(basis)
    z,h = project(z),project(h)
    return np.mean(h*h,1)-2*z@h.T/h.shape[1]


def coherent(cost):
    """Find compatible unsigned displacements, then synchronize directions."""
    bank = hypotheses()
    if cost.shape!=(4,len(bank)) or not np.isfinite(cost).all():
        raise ValueError('expected four motion profiles')
    d = np.minimum(np.linalg.norm(bank[:,None]-bank,axis=2),
                   np.linalg.norm(bank[:,None]+bank,axis=2))
    scores = cost[:,None,:]+.009*d[None]
    center = scores.min(2).sum(0).argmin()
    local = bank[scores[:,center].argmin(1)].copy()
    pivot = local[np.linalg.norm(local,axis=1).argmax()]
    local[local@pivot<0] *= -1
    return local


def inverse(frame, points, vectors, noise):
    """Blend bounded local inverse filters in sensor coordinates."""
    if frame.ndim!=3 or frame.shape[2]!=3 or frame.dtype!=np.uint8 or not .001<=noise<=1:
        raise ValueError('invalid exposure')
    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY).astype('f')
    n = 192
    x,y = frequencies(n)
    u,v = np.meshgrid(np.arange(n)-n//2,np.arange(n)-n//2)
    w = np.exp(-(u*u+v*v)/(2*36.**2))*np.outer(np.hanning(n),np.hanning(n))
    a = np.pad(gray,n,mode='reflect')
    out = np.zeros_like(a)
    norm = np.zeros_like(a)
    for (cx,cy),(dx,dy) in zip(points,vectors):
        j,i = np.rint([cx,cy]).astype(int)+n//2
        roi = np.s_[i:i+n,j:j+n]
        if a[roi].shape!=(n,n):
            continue
        h = np.sinc(x*dx+y*dy)
        gain = (h-h*h)/(h*h+noise*(1+32*(x*x+y*y)))
        delta = np.fft.irfft2(np.fft.rfft2(a[roi])*gain,s=(n,n))
        out[roi] += delta*w
        norm[roi] += w
    delta = (out/np.maximum(.15,norm))[n:-n,n:-n]
    return np.rint(frame+32*np.tanh(delta[...,None]/32)).clip(0,255).astype('uint8')


def regularized(frame, points, vectors, penalty=.025, robust=False):
    """Half-quadratic splitting with a sparse gradient prior on sensor tiles."""
    if frame.ndim!=3 or frame.shape[2]!=3 or frame.dtype!=np.uint8 or not .001<=penalty<=1:
        raise ValueError('invalid observation or regularization')
    n = 160
    x,y = frequencies(n)
    gx,gy = [np.exp(2j*np.pi*q)-1 for q in (x,y)]
    lap = abs(gx)**2+abs(gy)**2
    w = np.outer(np.hanning(n),np.hanning(n))
    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY).astype('f')
    a = np.pad(gray,n,mode='reflect')
    out = np.zeros_like(a)
    norm = np.zeros_like(a)
    for (cx,cy),(dx,dy) in zip(points,vectors):
        j,i = np.rint([cx,cy]).astype(int)+n//2
        roi = np.s_[i:i+n,j:j+n]
        z = a[roi]
        if z.shape!=(n,n):
            continue
        h = np.sinc(x*dx+y*dy)
        if robust:
            # Suppress the periodic boundary jump before attempting inversion.
            ramp = np.sin(.5*np.pi*np.clip(np.minimum(np.arange(n),np.arange(n)[::-1])/28.,0,1))**2
            taper = np.outer(ramp,ramp)
            z = taper*z+(1-taper)*np.mean(z)
            # Marginalize modest uncertainty in shutter duration. Variance in
            # the transfer operator penalizes hallucinated energy near zeros.
            hs = np.stack([np.sinc((x*dx+y*dy)*t) for t in (.8,.9,1.,1.1,1.2)])
            h = hs.mean(0)
            ridge = hs.var(0)+.018+.04*lap
        else:
            ridge = 0.
        source = np.fft.rfft2(z)
        est = source.copy()
        for beta in (.002,.004,.008,.016,.032,.064,.128,.256):
            u,v = [np.fft.irfft2(est*q,s=(n,n)) for q in (gx,gy)]
            shrink = np.maximum(0.,1.-penalty/(beta*(u*u+v*v+.01)**.7))
            div = np.conj(gx)*np.fft.rfft2(u*shrink)+np.conj(gy)*np.fft.rfft2(v*shrink)
            est = ((h+ridge)*source+beta*div)/(h*h+ridge+beta*lap)
        delta = np.fft.irfft2(est,s=(n,n))-z
        if robust:
            delta *= taper
        out[roi] += delta*w
        norm[roi] += w
    delta = (out/np.maximum(.12,norm))[n:-n,n:-n]
    return np.rint(frame+36*np.tanh(delta[...,None]/36)).clip(0,255).astype('uint8')


def travel(center, valid, matrix, velocity):
    """Move parts relative to the middle of the face without an overall translation."""
    aligned = velocity@np.asarray(matrix)[:,:2].T
    aligned -= np.median(aligned,axis=0)
    y,x = np.indices(valid.shape,dtype='f')
    weights = np.stack([np.exp(-.5*(((x-u)/52)**2+((y-v)/44)**2))for u,v in POINTS])
    field = np.einsum('khw,kd->hwd',weights,aligned.astype('f'))/np.maximum(.2,weights.sum(0))[...,None]
    field *= np.minimum(1.,14./np.maximum(np.linalg.norm(field,axis=2),.001))[...,None]
    field *= cv2.erode((valid>=.999).astype('f'),np.ones((25,25),'uint8'))[...,None]
    grid = np.stack((x,y),-1)
    return [cv2.remap(center,grid+sign*field,None,cv2.INTER_CUBIC,
                      borderMode=cv2.BORDER_REFLECT_101) for sign in (-.42,.42)]