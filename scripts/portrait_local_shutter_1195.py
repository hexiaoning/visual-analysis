"""Single-image regional motion hypotheses for a moving face."""
import cv2
import numpy as np
from portrait_contour_budget_1191 import plane


def axis(raw):
    """Find the weak gradient axis after normalizing local contrast."""
    y = plane(raw)[162:425,114:398]
    if np.ptp(y) < 1.:
        return np.float32([1.,0.]),1.
    rows = []
    for sigma in (1.5,3.,5.):
        a = cv2.GaussianBlur(y,(0,0),sigma)
        p = np.stack([cv2.Sobel(a,-1,k,1-k) for k in (1,0)],-1)
        mag = cv2.GaussianBlur((p*p).sum(-1),(0,0),11.)
        q = (p/np.sqrt(mag[...,None]+.5)).reshape(-1,2)
        rows.append(q.T@q)
    eig,v = np.linalg.eigh(np.mean(rows,0))
    d = v[:,0]
    return d*np.sign(d[np.abs(d).argmax()]),float((eig[0]+1.e-6)/(eig[1]+1.e-6))


def generate(raw,center):
    """Generate opposed shear, lens separation and depth changes about one midpoint."""
    plane(center)
    d,ratio = axis(raw)
    span = min(12.,20.*(1.-ratio))
    y,x = np.indices((512,512),dtype='f')
    taper = np.exp(-((x-256)/190)**6-((y-290)/173)**6)
    eye = np.exp(-((y-232)/66)**2)
    nose = np.exp(-((y-308)/55)**2-((x-256)/64)**2)
    mouth = np.exp(-((y-376)/55)**2)
    spread = np.tanh((x-256)/52)*eye
    twist = mouth-.55*eye-.3*nose
    shapes = (spread, twist, nose, .65*spread+.5*twist,
              .65*spread-.5*twist, twist-.55*nose, twist+.55*nose)
    out = [center]
    for shape in shapes:
        for direction in (-1.,1.):
            offset = (direction*span)*taper*shape
            out.append(cv2.remap(center,x+d[0]*offset,y+d[1]*offset,
                                 cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT101))
    return np.stack(out)

def ridges(center):
    """Locate faint dark line segments using opposed bright flanks."""
    y = plane(center)
    row,col = np.indices(y.shape,dtype='f')
    best = np.zeros_like(y)
    for width in (3.,5.,8.):
        g = cv2.GaussianBlur(y,(0,0),width*.45)
        for angle in np.arange(16)*np.pi/16:
            dx,dy = np.float32([np.cos(angle),np.sin(angle)])*width*1.45
            def sample(a,b):
                return cv2.remap(g,col+a,row+b,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT101)
            l,r = sample(dx,dy)-g,sample(-dx,-dy)-g
            dark = np.maximum(0.,.75*np.minimum(l,r)+.125*(l+r))
            def side(sign):
                return cv2.remap(dark,col+sign*dy,row-sign*dx,cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REFLECT101)
            coherent = np.minimum(dark,.5*(side(-1.)+side(1.)))
            best = np.maximum(best,coherent)
    return best*np.exp(-((row-242.)/64.)**6-((col-256.)/160.)**6)


def trace(center,gain):
    """Enhance only supported ridges, limiting extra contrast on strong lines."""
    if not 0 <= gain <= 3:
        raise ValueError("Invalid gain")
    signal = ridges(center)
    delta = gain*signal/(1.+(signal/12.)**2)
    return np.clip(np.rint(center-delta[...,None]),0,255).astype('u1')

def appearance(pic):
    """Regional unsigned gradient histograms. Diagnostic only, not a match decision."""
    from portrait_pose_control_1012 import WINDOWS
    y = plane(pic)
    out = []
    for sigma in (1.5,3.):
        z = cv2.GaussianBlur(y,(0,0),sigma)
        x,y1 = (cv2.Sobel(z,-1,k,1-k,scale=.125) for k in (1,0))
        mag,theta = cv2.cartToPolar(x,y1)
        hist = np.stack([mag*np.maximum(0.,np.cos(2*(theta-a)))**4
                         for a in np.arange(8,dtype='f')*(np.pi/8)],-1)
        hist = cv2.GaussianBlur(hist,(0,0),7.)
        for col,row,width in WINDOWS:
            tiles = cv2.resize(hist[row:row+88,col:col+width],(10,7),
                               interpolation=cv2.INTER_LINEAR).ravel()
            out.append(tiles/max(float(np.linalg.norm(tiles)),1.e-6))
    return np.stack(out).reshape(2,4,-1)

def equalize(raw,scale=1.):
    """Regularized directional boost without assuming exact shutter zeros."""
    from scipy.fft import rfft2,irfft2
    if not .25 <= scale <= 2.:
        raise ValueError("Scale out of range")
    v,ratio = axis(raw)
    y = plane(raw)
    a = np.pad(y,64,mode='reflect')
    u,w = np.fft.fftfreq(len(a))[:,None],np.fft.rfftfreq(len(a))[None,:]
    rad = u*u+w*w
    phase = v[0]*w+v[1]*u
    gain = min(3.,1./max(.1,ratio)-1.)
    response = scale*gain*phase**2/(rad+.001)*np.exp(-rad*24.)
    delta = irfft2(rfft2(a)*response.astype('f'))[64:-64,64:-64]
    return np.clip(np.rint(raw+25.*np.tanh(delta[...,None]/25.)),0,255).astype('u1')