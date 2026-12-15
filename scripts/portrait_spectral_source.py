"""Suppress narrow spectral peaks, then adjust detail on the remaining supported scales."""
import cv2
import numpy as np
from portrait_screen_hypotheses import _bytes, _check, blur


def periodic(signal):
    h,w = signal.shape
    high = signal-blur(signal,3.)
    window = np.hanning(h).astype(np.float32)[:,None]*np.hanning(w).astype(np.float32)
    # Estimate the envelope on a tapered view. Correct the untapered spectrum.
    freq = cv2.dft(high*window,flags=cv2.DFT_COMPLEX_OUTPUT)
    amp = cv2.magnitude(freq[:,:,0],freq[:,:,1])
    freq = cv2.dft(high,flags=cv2.DFT_COMPLEX_OUTPUT)
    p = np.log1p(amp)
    def ring(x,s):
        k = int(3*s+1)
        return blur(np.pad(x,k,mode='wrap'),s)[k:-k,k:-k]
    close = ring(p,1.4)
    far = ring(p,10.)
    yy,xx=np.meshgrid(np.fft.fftfreq(h),np.fft.fftfreq(w),indexing='ij')
    band = np.clip((np.hypot(yy,xx)-.060)/.054,0.,1.).astype(np.float32)
    notch = np.clip((close-far-.60)*.83,0.,1.)
    notch = cv2.dilate(notch,np.ones((5,5),np.uint8))
    weight = np.minimum(1.,ring(notch,1.)*1.18)*band
    weight = (weight+np.roll(weight[::-1,::-1],(1,1),(0,1)))*.5
    return signal-cv2.idft(freq*weight[:,:,None],flags=cv2.DFT_REAL_OUTPUT|cv2.DFT_SCALE)



def routes(image):
    _check(image)
    x=image.astype(np.float32)
    y=cv2.cvtColor(x,cv2.COLOR_BGR2GRAY)
    face=np.s_[155:411,128:384]
    r=y[face]
    y0=r
    amps=[]
    for s in (.72,1.45,3.,6.,12.):
        smooth=blur(r,s)
        amps.append(float(np.std(y0-smooth)))
        y0=smooth
    a,b,c,d,e=amps
    l,m=b/max(c,.01),c/max(d,.01)
    light=float(np.mean(r))
    if (l<.4 and m<.54 and (light<96. or a<.36)) or (m>.73 and l<1.05 and a<4.):
        return 'focus'
    if a<2.06 and .48<l and m<.80:
        return 'carrier'
    return 'regular'



def render(image):
    route=routes(image)
    signal=image.astype(np.float32)
    y=cv2.cvtColor(signal,cv2.COLOR_BGR2GRAY)
    clean=periodic(y)
    chroma=blur(signal-y[:,:,None],1.8)
    noise = (clean-blur(clean,.65))**2
    a,b,c,d,e,f = (blur(clean,r) for r in (.6,1.25,2.15,4.1,8.,14.))
    support = blur((b-d)**2,4.)
    trust = support/(support+4.*blur(noise,4.)+1.4)
    grad = lambda axis: cv2.Sobel(b,-1,axis,1-axis,scale=.125)
    dx,dy=grad(1),grad(0)
    xx,xy,yy=(blur(z,3.) for z in (dx*dx,dx*dy,dy*dy))
    coherence = np.sqrt((xx-yy)**2+4.*xy*xy)/(xx+yy+.5)
    amount = trust*(.35+.65*coherence)
    face = np.s_[166:406,126:386]
    grain = float(np.std((y-blur(y,.65))[face]))
    light = float(y[face].mean())
    ridge = float(np.std((c-d)[face]))/max(.1,float(np.std((d-e)[face])))
    noisy = float(np.clip((grain-1.55)/1.25,0.,1.))
    sharp = float(np.clip((ridge-.48)*6.,0.,1.))
    # Reduce the highest band for faint native detail or bright smooth areas.
    diffuse = (1.-noisy)*float(np.clip((light-134.)/33.,0.,1.))
    local = (.34+.28*sharp)*(1.-.75*diffuse)
    if route=='focus':
        base=blur(y,1.22)
        boost=1.55*(base-blur(y,3.8))+.40*(blur(y,2.)-blur(y,9.))
        out = base+44.*np.tanh(boost/44.)
    elif route=='carrier':
        base=blur(clean,3.55)
        boost=.82*(base-blur(clean,9.))+.51*(d-f)
        out = base+44.*np.tanh(boost/44.)
    else:
        guide = b + .34*noisy*sharp*(b-c)
        guide = guide+(local-.65)*(b-c)+amount*(a-b)*(.26+noisy*.55)
        smooth = blur(clean, 1.65+3.20*diffuse)
        guide = guide*(1.-diffuse)+diffuse*smooth
        correction = (.40-.26*noisy)*(.6+.55*sharp)*(d-f)+.21*(c-e)
        out = guide+47.*np.tanh(correction/47.)
    return _bytes(chroma+out[:,:,None])
