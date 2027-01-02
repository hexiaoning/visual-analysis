"""Single-observation spectacle contour hypotheses for aligned portraits."""
import cv2
import numpy as np

# Bridge location, gap, half widths, half heights, pitch difference, slopes, skew.
LOW = np.float32([178,205,5,27,34,24,24,-25,-.35,-.35,-.48])
HIGH = np.float32([294,260,30,65,70,46,46,34,.42,.32,.48])


def curves(params,n=80):
    v = np.asarray(params,'f')
    if v.ndim!=2 or v.shape[1]!=11 or not np.isfinite(v).all():
        raise ValueError("expected a matrix of rim parameters")
    x,y,g,w1,w2,h1,h2,d,a,b,k = [v[:,j,None] for j in range(11)]
    phase = np.arange(n,dtype='f')[None,:]*(2*np.pi/n)
    def shape(u):
        return np.sign(u)*abs(u)**.68
    u,t = shape(np.cos(phase)),shape(np.sin(phase))
    xs,ys = [],[]
    for side,w,h,slope in ((-1,w1,h1,a),(1,w2,h2,b)):
        dx = w*u*(1-.08*t)
        xs.append(x+side*(g/2+w)+dx+k*h*t)
        ys.append(y+side*d/2+t*h+slope*dx)
    return np.concatenate(xs,1),np.concatenate(ys,1)


def contour_map(raw):
    if raw.shape!=(512,512,3) or raw.dtype!=np.uint8:
        raise ValueError("expected aligned BGR8")
    gray = cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY).astype('f')
    def blur(a,s):
        return cv2.GaussianBlur(a,(0,0),s)
    def evidence(a,b):
        band = blur(gray,a)-blur(gray,b)
        return np.clip(band/np.sqrt(blur(band**2,12)+1.),-1.4,2.)
    return .55*evidence(5,1.2)+.45*evidence(12,2.8)


def fit(raw,seed=1186):
    signal = contour_map(raw)
    if np.max(signal[180:300,96:418])<.5:
        return []
    rng = np.random.default_rng(seed)
    def score(p):
        x,y = curves(p)
        s = cv2.remap(signal,x,y,cv2.INTER_LINEAR).reshape(len(p),2,80)
        # Normal sampling is more discriminative than darkness inside the orbit.
        xx,yy = np.roll(x.reshape(s.shape),1,2),np.roll(y.reshape(s.shape),1,2)
        dx,dy = (np.roll(a,-2,2)-a for a in (xx,yy))
        norm = np.sqrt(dx**2+dy**2+.01)
        u,v = (dy/norm).reshape(x.shape),(dx/norm).reshape(y.shape)
        def sample(r):
            return cv2.remap(signal,x+r*u,y-r*v,cv2.INTER_LINEAR).reshape(s.shape)
        contrast = s-.25*(sample(8)+sample(-8))
        # Weight the lower arc independently, so a strong eyebrow cannot
        # supply both sides of a narrow, spurious lens.
        a = .6*contrast.mean(2)+.4*contrast[:,:,10:31].mean(2)
        reg = ((p[:,0]-241)/66)**2+((p[:,1]-240)/34)**2
        reg += ((p[:,5]-p[:,6])/10)**2+((p[:,2]-15)/13)**2
        reg += ((p[:,3]+p[:,4]-101)/27)**2+((p[:,8]-p[:,9])/ .46)**2
        reg += ((p[:,5]+p[:,6]-61)/12)**2+((p[:,3]-p[:,4])/26)**2
        reg += ((p[:,7]-p[:,8]*p[:,3]-p[:,9]*p[:,4])/10)**2
        return .75*a.mean(1)+.25*a.min(1)-.027*reg
    results = []
    for _ in range(8):
        p = rng.uniform(LOW,HIGH,(1800,11)).astype('f')
        for temp in (.13,.09,.06,.04,.025,.014,.008,0.):
            s = score(p)
            best = p[np.argsort(-s)[:40]]
            if temp:
                jitter = rng.normal(size=(620,11)).astype('f')*(HIGH-LOW)*temp
                p = np.vstack([best,np.clip(best[rng.integers(40,size=620)]+jitter,LOW,HIGH)])
        results.append((float(s.max()),best[0]))
    chosen = []
    for value,p in sorted(results,key=lambda row:-row[0]):
        if value<.30 or (chosen and value<chosen[0][0]-.2):
            continue
        c = np.stack(curves(p[None]))
        if all(np.mean(np.linalg.norm(c-np.stack(curves(q[None])),axis=0))>=6 for _,q in chosen):
            chosen.append((value,p))
    return chosen[:3]


def layer(p,thickness):
    x,y = curves(np.asarray(p)[None],240)
    mask = np.zeros((512,512),'uint8')
    for q in np.stack([x,y],-1).reshape(2,-1,2):
        cv2.polylines(mask,[np.rint(q*16).astype('i')],True,255,thickness,cv2.LINE_AA,4)
    left,right = np.stack([x,y],-1).reshape(2,-1,2)
    cv2.line(mask,tuple(np.rint(left[220]*16).astype('i')),tuple(np.rint(right[140]*16).astype('i')),
             255,thickness,cv2.LINE_AA,4)
    return cv2.GaussianBlur(mask.astype('f')/255,(0,0),1.15)


def restore(raw,p):
    """Estimate local frame opacity by replaying motion against the observation."""
    y = cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY).astype('f')
    residual = cv2.GaussianBlur(y,(0,0),11)-y
    options = []
    for width in (3,5):
        m = layer(p,width)
        for span in (12,24,36,48):
            for slope in (-.3,0.,.3):
                kernel = np.zeros((span+1,span+1),'f')
                cv2.line(kernel,(0,round(span*(1-slope)/2)),(span,round(span*(1+slope)/2)),1.)
                replay = cv2.filter2D(m,-1,kernel/kernel.sum())
                high = replay-cv2.GaussianBlur(replay,(0,0),11)
                fit = float(np.sum(residual*high)/max(1.,np.sum(high**2)))
                improvement = float(2*fit*np.sum(residual*high)-fit**2*np.sum(high**2))
                if fit>0:
                    options.append((improvement,width,span,slope,fit,m,replay))
    if not options:
        return raw.copy(),{}
    _,width,span,slope,gain,m,replay = max(options,key=lambda r:r[0])
    strength = np.clip(gain,0,45)
    delta = strength*(replay-m)
    rgb = raw.astype('f')+delta[...,None]
    return np.clip(np.rint(rgb),0,255).astype('u1'),dict(width=width,span=span,slope=slope,gain=float(strength))