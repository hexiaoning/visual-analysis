"""Single-thumbnail hypotheses using differences between held-out detail examples."""
import cv2
import numpy as np
from portrait_preimage import BlockMeanCamera


def descriptor(x):
    if x.shape not in ((16,16,3),(32,32,3)) or x.dtype!=np.uint8:
        raise ValueError('expected one 16 or 32 pixel BGR thumbnail')
    n=len(x)
    y=cv2.cvtColor(x,cv2.COLOR_BGR2GRAY).astype('f')
    hi=y-cv2.GaussianBlur(y,(0,0),n/10.)
    w=np.s_[n//4:7*n//8,3*n//16:13*n//16]
    def unit(z):
        return z.ravel()/max(np.linalg.norm(z),1.e-6)
    return np.concatenate([unit(hi[w]),.35*unit(hi),.3*unit(y[w]-y[w].mean())])


def neighbors(obs,library):
    """Select close examples spanning opposite residuals in thumbnail space."""
    q=descriptor(obs)
    if library.ndim!=2 or library.shape[1]!=q.size or len(library)<4 or not np.isfinite(library).all():
        raise ValueError('invalid descriptors')
    delta=library-q
    cost=np.sum(delta*delta,1)
    shortlist=cost.argsort()[:48]
    error=delta[shortlist]
    scores=cost[shortlist,None]+cost[None,shortlist]+1.3*(error@error.T)
    np.fill_diagonal(scores,np.inf)
    i,j=np.unravel_index(np.argmin(scores),scores.shape)
    return int(shortlist[i]),int(shortlist[j])


def project(obs,source):
    descriptor(obs)
    cam=BlockMeanCamera(512//len(obs))
    return cam.project_smooth(obs,source)


def render(obs,prior,examples):
    descriptor(obs)
    cam=BlockMeanCamera(512//len(obs))
    if not cam.contains(obs,prior) or examples.shape!=(2,512,512,3) or examples.dtype!=np.uint8:
        raise ValueError('invalid seed or example pair')
    samples=[project(obs,x).astype('f') for x in examples]
    base=prior.astype('f')
    v,u=np.indices((512,512),dtype='f')
    weight=np.clip(2.2-((v-278)/150)**2-((u-256)/146)**2,0.,1.)
    out=[prior]
    for x in samples:
        # Keep observed colors. Borrow high-pass luminance and cap strong differences.
        delta=cv2.cvtColor(x-base,cv2.COLOR_BGR2GRAY)
        delta-=cv2.GaussianBlur(delta,(0,0),cam.scale*.55)
        fine=delta-cv2.GaussianBlur(delta,(0,0),2.2)
        for amount in (.4,.85):
            change=weight*(amount*64.*np.tanh(delta/64.)+.12*fine)
            draft=np.clip(np.rint(base+change[...,None]),0,255).astype('uint8')
            out.append(project(obs,draft))
    return np.stack(out)


def structure(obs,prior,examples):
    """Only use coarse displacements. No example texture is pasted into the prior."""
    descriptor(obs)
    cam=BlockMeanCamera(512//len(obs))
    if not cam.contains(obs,prior) or examples.shape!=(2,512,512,3) or examples.dtype!=np.uint8:
        raise ValueError('invalid seed or example pair')
    def smooth(x,s):
        return cv2.GaussianBlur(x,(0,0),s)
    def view(a):
        y=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY).astype('f')
        return np.clip(128.+2.*(smooth(y,2.)-smooth(y,13.)),0,255).astype('uint8')
    seed=view(prior)
    v,u=np.indices((512,512),dtype='f')
    grid=np.stack([u,v],-1)
    mask=np.clip(2.2-((v-278)/150)**2-((u-256)/146)**2,0.,1.)
    out=[prior]
    for x in examples:
        guide=view(x)
        def flow(a,b):
            return cv2.calcOpticalFlowFarneback(a,b,None,.5,4,35,4,7,1.5,0)
        d=flow(guide,seed)
        rev=cv2.remap(flow(seed,guide),grid+d,None,cv2.INTER_LINEAR)
        confidence=mask/(1.+np.sum((d+rev)**2,axis=2)/25.)
        # Favor smooth, bidirectionally supported changes and bound extrapolation.
        field=smooth(d*confidence[...,None],9.)/(smooth(confidence,9.)[...,None]+.2)
        bound=cam.scale*.5
        field*=np.minimum(1.,bound/(np.linalg.norm(field,axis=2)+1.e-5))[...,None]
        for amount in (-.8,1.):
            frame=cv2.remap(prior,grid+field*amount,None,cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_REFLECT_101)
            out.append(project(obs,frame))
    return np.stack(out)


def limit_source(record, similarity, max_rise=.10):
    """Veto increases in similarity to either example, retaining an eligible seed."""
    from portrait_exposure_replay_1038 import choose
    from portrait_cross_view_1046 import eligible
    sim=np.asarray(similarity,float)
    if (sim.shape!=(2,5) or not np.isfinite(sim).all() or np.max(np.abs(sim))>1.00001
            or not 0<=max_rise<=1 or len(record['rows'])!=5):
        raise ValueError('invalid source comparison')
    rise=(sim-sim[:,0:1]).max(0)
    allowed=[bool(eligible(row) and rise[i]<=max_rise) for i,row in enumerate(record['rows'])]
    edges={tuple(sorted(pair))for pair in record['links']}
    values=[]
    for i,row in enumerate(record['rows']):
        linked=not allowed[0] or i==0 or (0,i)in edges
        values.append(row['eye']+row['train'] if allowed[i] and linked else None)
    return dict(ids=choose(values,sorted(edges)),rise=rise.tolist(),allowed=allowed)