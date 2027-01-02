"""Local inversion of moving thin contours learned from simulated line exposures."""
import numpy as np
import cv2
from portrait_contour_budget_1191 import plane
from portrait_local_shutter_1195 import axis

# A strip along motion, expressed in fractions of a shutter width.
X = np.arange(-12,13,dtype='f')/12
Y = np.float32([-9,-3,0,3,9])


def features(z):
    delta = z-z[:,62:63]
    scale = np.sqrt(9.+np.mean(delta**2,axis=1,keepdims=True))
    return delta/scale,scale


def simulate(rng,n,robust=False):
    """Randomly superpose opaque rounded frames, soft creases and step edges."""
    def draw(a,b):
        return rng.uniform(a,b,(n,1,1)).astype('f')
    x = np.arange(-22 if robust else -18,23 if robust else 19,dtype='f')[None,None,:]/12*draw(15,55)
    y = Y[None,:,None]
    z = x*draw(-.25,.25)+y*draw(-.5,.5)
    for k in range(3):
        theta = draw(-np.pi,np.pi)
        c,s = np.cos(theta),np.sin(theta)
        u = x*c+y*s+draw(-14,14)
        v = -x*s+y*c
        if k==0:
            radius = draw(22,78)
            distance = np.hypot(u+radius,v)-radius
            w = draw(1.4,4.5)
            z -= draw(12,64)*(.5+.5*np.tanh((w-np.abs(distance))/draw(1.2,3.)))
        elif k==1:
            z += draw(-26,26)*np.tanh(u/draw(2.,12.))
        else:
            z += draw(-26,12)*np.exp(-.5*(u/draw(2.,10.))**2)
    total = np.cumsum(z,axis=2)
    if not robust:
        obs = (total[:,:,12:]-total[:,:,:-12]+.5*(z[:,:,:-12]-z[:,:,12:]))/12
        obs += rng.standard_normal(obs.shape,dtype='f')*draw(.2,1.6)
        x,scale = features(obs.reshape(n,-1))
        return x,(z[:,2,18]-obs[:,2,12])[:,None]/scale
    half = rng.integers(4,11,(n,1,1))
    idx = np.arange(10,35)[None,None,:]
    def at(field,offset):
        return np.take_along_axis(field,idx+offset,axis=2)
    obs = (at(total,half)-at(total,-half)+.5*(at(z,-half)-at(z,half)))/(2*half).astype('f')
    if robust:
        # Adjacent interpolated sensor samples share structured errors.
        noise = rng.standard_normal((n,5,29),dtype='f')
        noise = sum(noise[:,:,j:j+25] for j in range(5))*.45
        obs += noise*draw(.5,3.5)
        obs += draw(-4.,4.)*np.cos(x[:,:,10:35]*draw(.12,1.3)+draw(0,6.28)+y*draw(-1.,1.))
    obs += rng.standard_normal(obs.shape,dtype='f')*draw(.2,1.6)
    x,scale = features(obs.reshape(n,-1))
    return x,(z[:,2,22]-obs[:,2,12])[:,None]/scale


def train(steps=2200,seed=1196,robust=False):
    """Streaming training with no source photos or test frames."""
    rng = np.random.default_rng(seed)
    dims = [125,96,48,1]
    params = []
    for a,b in zip(dims,dims[1:]):
        params.extend([rng.standard_normal((a,b),dtype='f')*np.float32((1./a)**.5),
                       np.zeros(b,'f')])
    m,v = [[np.zeros_like(p) for p in params] for _ in range(2)]
    batch = 256
    for step in range(steps):
        x,y = simulate(rng,batch,robust)
        a,b,c,d,e,f = params
        h = np.maximum(x@a+b,0.)
        t = np.maximum(h@c+d,0.)
        err = (t@e+f-y).clip(-2.,2.)/batch
        dt = (err@e.T)*(t>0)
        dh = (dt@c.T)*(h>0)
        grads = [x.T@dh,dh.sum(0),h.T@dt,dt.sum(0),t.T@err,err.sum(0)]
        rate = .001*(1.-.85*step/steps)
        for p,u,w,g in zip(params,m,v,grads):
            u *= .9
            u += .1*g
            w *= .999
            w += .001*g*g
            p -= rate*u/(np.sqrt(w)+1.e-7)
    return params


def predict(x,params):
    a,b,c,d,e,f = params
    return np.maximum(np.maximum(x@a+b,0.)@c+d,0.)@e+f

def recover(raw,params,width,direction):
    y = plane(raw)
    d = np.asarray(direction,dtype='f')
    if d.shape!=(2,) or not .999<np.linalg.norm(d)<1.001 or not 12<=width<=60:
        raise ValueError("Invalid motion")
    row,col = np.mgrid[150:444,80:432].astype('f')
    dx = (X*width*d[0]-Y[:,None]*d[1]).ravel()
    dy = (X*width*d[1]+Y[:,None]*d[0]).ravel()
    delta = np.zeros_like(y)
    for start in range(0,len(row),32):
        a,b = row[start:start+32],col[start:start+32]
        z = cv2.remap(y,b.reshape(-1,1)+dx,a.reshape(-1,1)+dy,
                      cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT101)
        x,scale = features(z)
        delta[start+150:start+150+len(a),80:432] = (scale*predict(x,params)).reshape(a.shape)
    taper = np.exp(-((row-295)/131)**12-((col-256)/158)**12)
    delta[150:444,80:432] *= taper
    return np.rint(raw+44*np.tanh(delta[...,None]/44)).clip(0,255).astype('u1')


def generate(raw,params):
    direction,_ = axis(raw)
    out,info = [],[]
    for angle in (0.,-.22,.22):
        c,s = np.cos(angle),np.sin(angle)
        d = np.float32([[c,-s],[s,c]])@direction
        for width in (18,27,36,45):
            out.append(recover(raw,params,width,d))
            info.append((width,d.tolist()))
    return np.stack(out),info

def fit_curves(raw,seed=1196,*,strong=False,prior=None):
    """Compare moving contours using their projected width along each normal."""
    from portrait_rim_1186 import LOW,HIGH,curves
    y = cv2.GaussianBlur(plane(raw),(0,0),1.65)
    axis0,_ = axis(raw)
    rng = np.random.default_rng(seed)
    low,high = np.r_[LOW,16.,-.34],np.r_[HIGH,54.,.34]
    low[1] = 230.
    high[1] = 264.
    signal = cv2.GaussianBlur(y,(0,0),7.)-y
    signal /= np.sqrt(cv2.GaussianBlur(signal**2,(0,0),11.)+1.)
    if prior is not None:
        a = plane(prior)
        edge = cv2.GaussianBlur(a,(0,0),6.)-cv2.GaussianBlur(a,(0,0),1.4)
        edge = np.tanh(edge/9.)
    def score(p):
        n = 48
        x,z = curves(p[:,:11],n)
        def grad(q):
            a = q.reshape(-1,2,n)
            return (np.roll(a,-1,2)-np.roll(a,1,2)).reshape(x.shape)
        a,b = grad(z),-grad(x)
        length = np.hypot(a,b)+1.e-5
        a,b = a/length,b/length
        c,s = np.cos(p[:,12,None]),np.sin(p[:,12,None])
        u,v = axis0
        r = np.hypot(2.8,.5*p[:,11,None]*(a*(c*u-s*v)+b*(s*u+c*v)))
        def sample(t):
            return cv2.remap(y,x+a*t,z+b*t,cv2.INTER_LINEAR)
        mid = .5*sample(0)+.25*(sample(.64*r)+sample(-.64*r))
        q,w = sample(r+5)-mid,sample(-r-5)-mid
        dark = np.minimum(q,w)*.65+.175*(q+w)
        vals = np.tanh(dark*(r+2.)/58.).reshape(-1,2,n)
        center = cv2.remap(signal,x,z,cv2.INTER_LINEAR).reshape(-1,2,n)
        vals = .65*vals+.35*np.tanh(center)
        # Balance top, bottom and sides rather than letting the brow dominate.
        arcs = np.roll(vals,6,2).reshape(-1,2,4,12).mean(-1)
        objective = .5*arcs.mean((1,2))+.32*arcs[:,:,1].mean(1)+.18*arcs.min((1,2))
        if prior is not None:
            hint = cv2.remap(edge,x,z,cv2.INTER_LINEAR).reshape(-1,2,n)
            objective += .40*hint.mean((1,2))+.25*hint[:,:,6:19].mean((1,2))
        x,y0,g,l,r,h,k,d,a,b,t,w,angle = p.T
        reg = ((x-240)/55)**2+((y0-240)/25)**2+((g-15)/10)**2
        reg += ((l+r-102)/20)**2+((h+k-60)/12)**2+((l-r)/26)**2
        reg += ((h-k)/9)**2+((d-a*l-b*r)/12)**2+((w-33)/14)**2
        bottom = np.stack([y0-d*.5+h,y0+d*.5+k])
        reg += np.sum((np.minimum(0.,bottom-257)/7.)**2,axis=0)
        if not strong:
            return objective-.017*reg
        reg += ((l+r+g-122)/15)**2+((d+k-h)/13)**2+((y0-244)/13)**2
        reg += ((x+(r-l)*.5-253)/26)**2
        return objective-.018*reg
    results = []
    for _ in range(8):
        p = rng.uniform(low,high,(1800,13)).astype('f')
        for rate in (.12,.09,.06,.04,.03,.02,.012,.008,.004,0.):
            merit = score(p)
            best = p[np.argsort(-merit)[:36]]
            if rate:
                noise = rng.standard_normal((600,13))*(high-low)*rate
                p = np.vstack([best,np.clip(best[rng.integers(36,size=600)]+noise,low,high)]).astype('f')
        results.append((float(merit.max()),best[0]))
    return sorted(results,key=lambda a:-a[0])


def render(raw,p,*,shared=False):
    from portrait_rim_1186 import layer
    m = layer(p[:11],4)
    u,v = axis(raw)[0]
    c,s = np.cos(p[12]),np.sin(p[12])
    d = np.float32([u*c-v*s,u*s+v*c])*p[11]
    row,col = np.indices(m.shape,dtype='f')
    avg = sum(cv2.remap(m,col+x*d[0],row+x*d[1],cv2.INTER_LINEAR)
              for x in np.linspace(-.5,.5,21,dtype='f'))/21.
    y = plane(raw)
    def blur(z,sigma):
        return cv2.GaussianBlur(z,(0,0),sigma)
    k = avg-blur(avg,10.)
    gain = blur(k*(blur(y,10.)-y),20.)/(blur(k*k,20.)+.001)
    if shared:
        gain = .65*gain+.35*np.mean(gain[m>.5])
    gain = np.clip(gain,0.,52.)
    out = raw+((avg-m)*gain)[...,None]
    return np.rint(out).clip(0,255).astype('u1')

def blend(raw,contours,local):
    """Use the robust patch consensus only outside the proposed opaque lines."""
    y = plane(raw)
    if (local.shape!=(12,512,512,3) or contours.shape!=(8,512,512,3)
            or local.dtype!=np.uint8 or contours.dtype!=np.uint8):
        raise ValueError("Expected twelve patch estimates and eight frame hypotheses")
    def blur(a,sigma):
        return cv2.GaussianBlur(a,(0,0),sigma)
    delta = np.stack([plane(q)-y for q in local])
    mean = delta.mean(0)
    confidence = (mean**2+1.)/(np.mean(delta**2,axis=0)+1.)
    adjustment = blur(confidence,3.)*mean
    adjustment += .65*(y-blur(y,1.6))
    output = []
    for q in contours:
        line = plane(q)-y
        weight = np.exp(-blur(line*line,3.)/70.)
        v = q+(weight*adjustment)[...,None]
        output.append(np.clip(np.rint(v),0,255).astype('u1'))
    return np.stack(output)

def propose(raw,prior,mask,details):
    """Require an independent glasses proposal before looking for a curved frame."""
    from portrait_rim_evidence_1187 import verify
    if not details['active'] or not verify(raw,prior,mask)['supported']:
        return []
    return fit_curves(raw,prior=prior)

def crisp(pool):
    """Limit the fine-detail boost to a small range around each fitted contour."""
    if pool.shape!=(8,512,512,3) or pool.dtype!=np.uint8:
        raise ValueError("Expected eight contour proposals")
    out = []
    for pic in pool:
        y = plane(pic)
        fine = y-cv2.GaussianBlur(y,(0,0),1.15)
        out.append(np.rint(pic+6.*np.tanh(fine[...,None]/6.)).clip(0,255).astype('u1'))
    return np.stack(out)


def _hypotheses(raw,params,decode,parse):
    """All proposals originate from one aligned crop. No reference inputs."""
    from portrait_rim_evidence_1187 import evidence,support,verify
    plane(raw)
    from portrait_camera_979 import condition
    base = condition(raw,False)
    prior = decode(base)
    mask,meta = support(evidence(prior,parse))
    if not meta['active'] and verify(raw,prior,mask)['supported']:
        prior = cv2.flip(decode(cv2.flip(base,1)),1)
        mask,meta = support(evidence(prior,parse))
    options = propose(raw,prior,mask,meta)
    if not options:
        return np.empty((0,512,512,3),dtype='u1'),prior
    contours = np.stack([render(raw,p,shared=True) for _,p in options])
    local,_ = generate(raw,params)
    return blend(raw,contours,local),prior

def texture(raw,proposal,prior):
    """Test a decoder's fine texture with independent contrast for each face region."""
    y = plane(proposal)
    a = plane(prior)
    g = plane(raw)
    def smooth(z,s):
        return cv2.GaussianBlur(z,(0,0),s)
    detail = a-smooth(a,8.)
    energy = np.sqrt(smooth(detail*detail,12.)+2.)
    orig = g-smooth(g,9.)
    target = np.sqrt(smooth(orig*orig,12.)+4.)
    corr = smooth(orig*detail,12.)/(target*energy)
    hint = detail*np.clip(1.45*target/energy,.45,1.6)
    weight = np.clip(.6+.5*corr,.3,1.)
    diff = y-smooth(y,8.)
    line = smooth((y-g)**2,4.)
    weight *= .4+.6*np.exp(-line/80.)
    return np.stack([np.clip(np.rint(proposal+(k*weight*(hint-diff))[...,None]),
                             0,255).astype('u1') for k in (.45,.9)])

def candidates(raw,params,decode,parse,assess):
    """Offline glasses branch. The caller handles abstention using the general model."""
    frames,prior = _hypotheses(raw,params,decode,parse)
    if not len(frames):
        return [],None
    report = assess(raw,frames)
    if not report['ids']:
        frames = crisp(frames)
        report = assess(raw,frames)
    if not report['ids']:
        return [],None
    anchor = frames[report['ids'][0]]
    options = np.vstack([anchor[None],texture(raw,anchor,prior)])
    final = assess(raw,options)
    return [options[j] for j in final['ids']],final