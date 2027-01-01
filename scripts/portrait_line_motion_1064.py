"""Local continuous line exposures inferred from a single aligned photograph."""
import cv2
import numpy as np


def path(crop):
    """Estimate uniform motion by the first spectral minimum across orientations."""
    if crop.shape != (192,256) or not np.isfinite(crop).all():
        raise ValueError("expected a finite 192 x 256 luminance patch")
    window = np.outer(np.hanning(192),np.hanning(256))
    band = crop-cv2.GaussianBlur(crop,(0,0),6.)
    fft = np.fft.fftshift(np.fft.fft2(window*band,s=(256,256)))
    power = np.log1p(np.abs(fft)).astype('f')
    f = np.arange(-128,128,dtype='f')
    radius = np.rint(np.hypot(f[:,None],f)).astype(int)
    floor = np.bincount(radius.ravel(),power.ravel())/np.maximum(1,np.bincount(radius.ravel()))
    # Average along lines orthogonal to each proposed trajectory.
    t = np.arange(72,dtype='f')[:,None,None]*np.pi/72
    u = np.arange(0,85,dtype='f')[None,None,:]
    v = np.arange(-40,41,dtype='f')[None,:,None]
    x = 128 + np.cos(t)*u - np.sin(t)*v
    y = 128 + np.sin(t)*u + np.cos(t)*v
    z = cv2.remap((power-floor[radius]).astype('f'),x.reshape(-1,85),y.reshape(-1,85),
                  cv2.INTER_LINEAR).reshape(72,81,85).mean(1)
    k = np.arange(7,46)
    # Demand a trough at one cycle and a rebound on its far side.
    value = .5*(z[:,np.rint(.45*k).astype(int)]+z[:,np.rint(1.45*k).astype(int)])-z[:,k]
    idx,j = np.unravel_index(value.argmax(),value.shape)
    length = 256./k[j]
    return (float(length*np.cos(t[idx,0,0])),float(length*np.sin(t[idx,0,0])),float(value[idx,j]))


def estimate(raw):
    if raw.shape != (512,512,3) or raw.dtype != np.uint8:
        raise ValueError("expected 512px BGR8")
    y = cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY).astype('f')
    return [path(y[c-96:c+96,128:384]) for c in (234,354)]


def inverse(raw, motion, ratio):
    """Wiener correction under a centered continuous uniform shutter."""
    dx,dy,_ = motion
    y = cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY).astype('f')
    fy = np.fft.fftfreq(640)[:,None]
    fx = np.fft.rfftfreq(640)[None,:]
    h = np.sinc((fx*dx+fy*dy)*ratio)
    f2 = fx*fx+fy*fy
    filt = (h-h*h)/(h*h+.025+2.*f2)
    z = np.fft.rfft2(np.pad(y,64,mode='reflect'))
    return np.fft.irfft2(z*filt,s=(640,640))[64:-64,64:-64].astype('f')


def variants(raw):
    motions = estimate(raw)
    v = np.arange(512,dtype='f')[:,None]
    mix = np.clip((v-255)/80.,0.,1.)
    yield raw
    for ratio in (.65,1.,1.3):
        a,b = [inverse(raw,m,ratio) for m in motions]
        delta = 30*np.tanh(((1-mix)*a+mix*b)/30.)
        yield np.clip(np.rint(raw+delta[...,None]),0,255).astype('uint8')


def guided(raw, decoded, motion):
    """Fit evidence to a decoder proposal through a centered line shutter."""
    dx,dy,_ = motion
    fy = np.fft.fftfreq(640)[:,None]
    fx = np.fft.rfftfreq(640)[None,:]
    h = np.sinc(fx*dx+fy*dy)
    def spectrum(x):
        y = cv2.cvtColor(x,cv2.COLOR_BGR2GRAY).astype('f')
        return np.fft.rfft2(np.pad(y,64,mode='reflect'))
    evidence = spectrum(raw)
    prior = spectrum(decoded)
    # Preserve measured low frequencies and shrink high-frequency guesses.
    penalty = .018 + .9*(fx*fx+fy*fy)
    z = (h*evidence + penalty*prior)/(h*h+penalty)
    return np.fft.irfft2(z,s=(640,640))[64:-64,64:-64].astype('f')


def endpoints(raw, decoded):
    """Two opposite relative eye/lip displacements after common translation."""
    if decoded.shape != (512,512,3) or decoded.dtype != np.uint8:
        raise ValueError("expected a 512px decoded BGR8 face")
    upper,lower = estimate(raw)
    a,b = [guided(raw,decoded,m) for m in (upper,lower)]
    u,v = [np.array(m[:2]) for m in (upper,lower)]
    if u@v < 0:
        v = -v
    delta = v-u
    delta *= min(1.,9./max(.01,np.linalg.norm(delta)))
    y,x = np.indices((512,512),dtype='f')
    blend = np.clip((y-250.)/90.,0.,1.)
    blend = blend*blend*(3-2*blend)
    tone = (1-blend)*a+blend*b
    chroma = decoded.astype('f')-cv2.cvtColor(decoded,cv2.COLOR_BGR2GRAY)[...,None]
    center = np.rint(tone[...,None]+chroma).clip(0,255).astype('uint8')
    yield decoded
    yield center
    for sign in (-1,1):
        factor = sign*.5*(blend-.5)
        coords = np.stack([x+factor*delta[0],y+factor*delta[1]],-1).astype('f')
        yield cv2.remap(center,coords,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT)


def supported(raw, proposal):
    """Retain native edges and gate the prior by signed local agreement."""
    def blur(x,s):
        return cv2.GaussianBlur(x,(0,0),s)
    def band(x):
        y = cv2.cvtColor(x,cv2.COLOR_BGR2GRAY).astype('f')
        return y, y-blur(y,1.25), blur(y,1.25)-blur(y,4.)
    y,fine,mid = band(raw)
    _,pf,pm = band(proposal)
    def energy(x):
        return blur(x*x,5.)
    corr = blur(mid*pm,5.) / np.sqrt((energy(mid)+.25)*(energy(pm)+.25))
    weight = np.clip((corr-.25)*1.75,0,1)
    # Use local contrast from the observed image, not decoder brightness.
    ratio = np.sqrt((energy(mid)+1)/(energy(pm)+1))
    texture = weight*np.clip(ratio,.25,1.)*(pf+.32*pm)
    for boost in (.45,1.,1.6):
        delta = boost*(.75*fine+.25*mid) + texture
        yield np.rint(raw+np.clip(delta,-12.,12.)[...,None]).clip(0,255).astype('uint8')