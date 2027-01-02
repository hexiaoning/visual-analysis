"""Joint sampling of local alignment offsets on a tree of overlapping face patches."""
import cv2
import numpy as np


def gray(x):
    if x.shape != (512,512,3) or x.dtype != np.uint8:
        raise ValueError('Expected aligned BGR8')
    return cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype('f')


def smooth(x,sigma):
    return cv2.GaussianBlur(x,(0,0),sigma)


def likelihood(raw,guide,radius=12):
    """Return relative support for sampling the guide at each integer displacement."""
    def bands(pic):
        y = gray(pic)
        g = smooth(y,2.)
        return [np.stack([cv2.Sobel(g,-1,j,1-j) for j in (0,1)],-1),
                smooth(y,1.)-smooth(y,3.)]
    if not isinstance(radius,int) or not 1<=radius<=16:
        raise ValueError('Invalid radius')
    a,b = bands(raw),bands(guide)
    v,u = np.mgrid[-radius:radius+1,-radius:radius+1]
    scores = []
    for y in range(160,449,24):
        for x in range(112,401,24):
            value = -(u*u+v*v)/180.
            for left,right,gain in zip(a,b,[8.,5.]):
                target = left[y-22:y+22,x-22:x+22]
                if np.mean(target**2)<.1:
                    continue
                k = 22+radius
                region = right[y-k:y+k,x-k:x+k]
                value += gain*cv2.matchTemplate(region,target,cv2.TM_CCORR_NORMED)
            scores.append(value)
    return np.array(scores).reshape(13,13,*u.shape)


def sample(scores,n,seed=0,vertical=False):
    """Exact sum-product for one tree, followed by conditional draws from its root."""
    if (scores.ndim!=4 or scores.shape[:2]!=(13,13) or scores.shape[2]!=scores.shape[3]
            or scores.shape[2]%2!=1 or not np.isfinite(scores).all() or not 1<=n<=64):
        raise ValueError('Invalid patch scores or count')
    rng = np.random.default_rng(seed)
    a = (scores.swapaxes(0,1) if vertical else scores).astype(float,copy=True)
    side = a.shape[-1]
    offsets = np.arange(side)-side//2
    trans = np.exp(-.5*((offsets[:,None]-offsets)/2.6)**2)
    nodes = [(i,j) for i in range(13) for j in range(13)]
    nodes.sort(key=lambda p:abs(p[0]-6)+abs(p[1]-6))
    parents = {}
    for i,j in nodes[:0:-1]:
        parent = (i,j+int(np.sign(6-j))) if j!=6 else (i+int(np.sign(6-i)),j)
        parents[i,j] = parent
        a[parent] += np.log(trans@np.exp(a[i,j]-a[i,j].max())@trans.T)
    out = np.zeros((n,13,13,2),int)
    for i,j in nodes:
        weights = np.exp(a[i,j]-a[i,j].max())[None].repeat(n,axis=0)
        if (i,j) in parents:
            y,x = parents[i,j]
            dx,dy = out[:,y,x].T+side//2
            weights *= trans[dy,:,None]*trans[dx,None,:]
        cdf = np.cumsum(weights.reshape(n,-1),axis=1)
        ids = (cdf < rng.random((n,1))*cdf[:, -1:]).sum(1)
        out[:,i,j] = np.stack([ids%side,ids//side],1)-side//2
    return out.swapaxes(1,2) if vertical else out


def render(raw,guide,offsets):
    if offsets.shape != (13,13,2) or not np.isfinite(offsets).all() or np.max(np.abs(offsets))>16:
        raise ValueError('Invalid displacement')
    obs = gray(raw)
    y,x = np.indices(obs.shape,dtype='f')
    field = cv2.remap(offsets.astype('f'),(x-112)/24,(y-160)/24,
                      cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    field = smooth(field,6.)
    q = cv2.remap(gray(guide),x+field[:,:,0],y+field[:,:,1],
                  cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT_101)
    u,v = q-smooth(q,2.),obs-smooth(obs,2.)
    agreement = smooth(u*v,4.)/np.sqrt((smooth(u*u,4.)+.25)*(smooth(v*v,4.)+.25))
    delta = q-obs+.6*smooth(obs-q,6.)+.16*u+1.25*np.clip(agreement,0,1)*v
    return np.rint(np.clip(raw.astype('f')+delta[...,None],0,255)).astype('u1')


def generate(raw,guide,n=4):
    scores = likelihood(raw,guide)
    fields = np.concatenate([sample(scores,n,seed=j,vertical=bool(j)) for j in range(2)])
    mean = fields.mean(0)
    return np.stack([render(raw,guide,f) for f in [mean,*fields]])

def transfer(raw,anchor,guide,seed=0):
    """Warp a decoded face toward a sampled motion phase, retaining measured fine edges."""
    obs,base,phase = map(gray,(raw,anchor,guide))
    cost = .4*likelihood(raw,anchor)+.6*likelihood(guide,anchor)
    fields = np.concatenate([sample(cost*1.8,4,seed+j,bool(j)) for j in range(2)])
    y,x = np.indices(obs.shape,dtype='f')
    out = []
    for q in (fields.mean(0),fields[0],fields[-1]):
        f = smooth(cv2.remap(q.astype('f'),(x-112)/24,(y-160)/24,
                           cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE),5.)
        aligned = cv2.remap(base,x+f[:,:,0],y+f[:,:,1],cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_REFLECT_101)
        a = aligned-smooth(aligned,7.)
        b = phase-smooth(phase,7.)
        scale = np.sqrt((smooth(b*b,12.)+9)/(smooth(a*a,12.)+9))
        adjust = np.clip(scale,.45,1.45)*a
        for weight in (.45,.85):
            change = smooth(phase-obs,7.)+weight*adjust+(1-weight)*b
            change += weight*.9*(phase-smooth(phase,2.))
            out.append(np.clip(np.rint(raw.astype('f')+(change-(obs-smooth(obs,7.)))[...,None]),0,255).astype('u1'))
    return np.stack(out)