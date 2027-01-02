"""Research only. Generate two relative-motion hypotheses from one aligned portrait."""
import cv2
import numpy as np
from portrait_pose_control_1012 import WINDOWS

def patches(raw):
    if raw.shape!=(512,512,3) or raw.dtype!=np.uint8:
        raise ValueError('expected aligned BGR8')
    y=cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY).astype('f')
    hi=y-cv2.GaussianBlur(y,(0,0),7.)
    z=hi/np.sqrt(cv2.GaussianBlur(hi**2,(0,0),10)+4)
    window=np.outer(np.hanning(160),np.hanning(160))
    return np.stack([z[v-36:v+124,u+w//2-80:u+w//2+80]*window for u,v,w in WINDOWS])

def spectrum(raw):
    f=np.fft.fft2(patches(raw))
    power=np.log(1+np.abs(f)**2).astype('f')
    return np.stack([x-np.fft.ifftshift(cv2.GaussianBlur(np.fft.fftshift(x),(0,0),5))for x in power])

def fit(raw):
    p=spectrum(raw)
    t=np.arange(-48,49,dtype='f')
    length=np.arange(10.,83.,1.,dtype='f')
    freq=length[:,None]*t/160
    models=(1+2*sum(np.cos(freq*(2*np.pi*k/7))for k in (1,2,3)))/7
    templates=np.log(.035+np.minimum(models**2,1.))
    templates-=cv2.GaussianBlur(templates,(0,1),5.)
    w=np.exp(-(t/24)**4)
    templates*=w
    templates/=np.linalg.norm(templates,axis=1,keepdims=True)
    scores=[]
    for a in np.arange(60)*np.pi/60:
        u,v=float(np.cos(a)),float(np.sin(a))
        b=np.arange(-32,33,dtype='f')[:,None]
        line=cv2.remap(p.transpose(1,2,0),t*u-b*v,t*v+b*u,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
        profile=np.einsum('ijk,ij->kj',line,np.exp(-(b/17)**2)*np.ones_like(t))
        scores.append((profile@templates.T).reshape(4,-1))
    s=np.array(scores).transpose(1,0,2)
    angles=np.arange(60)*np.pi/60
    grid=np.stack([np.cos(angles),np.sin(angles)],-1)[:,None]*length[:,None]
    return s,grid

def sweep(raw):
    scores,grid=fit(raw)
    g=grid.reshape(-1,2)
    a=scores.reshape(4,-1)
    best=g[a.mean(0).argmax()]
    # Align the sign of the local estimates to a common time direction.
    vectors=g*np.where(g@best<0,-1.,1.)[:,None]
    distance=np.linalg.norm(vectors-best,axis=1)
    choice=(a-.18*distance**2).argmax(1)
    return best, vectors[choice]

def invert(raw, vectors, scale, penalty, taps):
    n=320
    f=np.fft.fftfreq(n).astype('f')
    x,y=np.meshgrid(f,f)
    luma=cv2.cvtColor(raw,6).astype('f')
    total=np.zeros((2,512,512),'f')
    weight=np.zeros_like(luma)
    pad=np.pad(luma,160,mode='reflect')
    freq=x*x+y*y
    win=np.outer(np.hanning(n),np.hanning(n)).astype('f')**2
    for (u,v,w),vec in zip(WINDOWS,vectors):
        u+=w//2
        v+=44
        sl=np.s_[v:v+n,u:u+n]
        block=pad[sl]
        phase=(x*vec[0]+y*vec[1])*scale
        time=np.linspace(-1,1,taps,dtype='f')
        h=np.exp(-1j*np.pi*(time[:,None,None]*(taps-1)/taps)*phase)
        a=h.mean(0).real
        b=(time[:,None,None]*h).mean(0).imag
        den=a*a+.25*b*b+penalty*(1+60*freq)
        source=np.fft.fft2(block)
        for j,sign in enumerate((-1,1)):
            change=np.fft.ifft2(source*((a-1j*.44*sign*b+penalty*(1+60*freq))/den-1)).real
            tile=np.s_[max(0,v-160):min(512,v+160),max(0,u-160):min(512,u+160)]
            part=np.s_[max(0,160-v):min(n,672-v),max(0,160-u):min(n,672-u)]
            total[j][tile]+=(change*win)[part]
        weight[tile]+=win[part]
    return total/np.maximum(weight,.32)

def views(raw, best, vec, scale, penalty, taps, amount, strength):
    delta=invert(raw,vec,scale,penalty,taps)
    y,x=np.indices((512,512),dtype='f')
    shift=np.zeros((512,512,2),'f')
    weight=np.full((512,512),.02,'f')
    for (u,v,w),q in zip(WINDOWS,vec):
        t=np.exp(-.5*((x-u-w//2)**2+(y-v-44)**2)/46**2)
        shift+=t[...,None]*(q-best)
        weight+=t
    shift*=amount/weight[...,None]
    out=[]
    for sign,d in zip((-1,1),delta):
        correction=d*strength
        band=correction+cv2.cvtColor(raw,6).astype('f')
        correction+=.42*(cv2.GaussianBlur(band,(0,0),1.)-cv2.GaussianBlur(band,(0,0),6.))
        pic=raw+np.clip(correction,-40,40)[...,None]
        moved=cv2.remap(cv2.GaussianBlur(pic,(0,0),.8),np.stack([x,y],-1)-sign*shift,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT101)
        out.append(np.clip(np.rint(moved),0,255).astype('u1'))
    return np.stack(out)

def propose(raw):
    """Two span hypotheses. The sign of the sweep does not establish chronology."""
    best,vec=sweep(raw)
    bank=[]
    for scale,gain,boost,sign in ((1.,1.1,.85,1),(1.15,1.54,.6,-1)):
        a,b=views(raw,best,vec,scale,.022,21,.35,1.).astype('f')
        pic=(a+b)*.5+sign*gain*.5*(a-b)
        y=cv2.cvtColor(pic,cv2.COLOR_BGR2GRAY)
        correction=boost*(y-cv2.GaussianBlur(y,(0,0),.85 if sign>0 else .95))
        if sign>0:
            pic=pic+correction[...,None]+.3*cv2.GaussianBlur(raw-pic,(0,0),1.8)
        else:
            pic=pic+correction[...,None]
        bank.append(np.rint(pic).clip(0,255).astype('u1'))
    return np.stack(bank),best,vec


def accepted(report, support, alignment):
    """Keep the shared clarity, replay, feature and distinctness gates intact."""
    from portrait_display_probes_1115 import select
    if len(support)!=4 or not np.isfinite([*support,alignment]).all():
        return []
    if min(support)<.5 or alignment<.4:
        return []
    return select(report['rows'],report['links'])