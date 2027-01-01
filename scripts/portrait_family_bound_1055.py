"""Full-support reference diagnostics for single-thumbnail reconstruction."""
import cv2
import numpy as np

from portrait_preimage import BlockMeanCamera


def face_variant(anchor,source,scale):
    if (anchor.shape!=(512,512,3) or source.shape!=anchor.shape
            or source.dtype!=np.uint8 or anchor.dtype!=np.uint8 or scale not in (16,32)):
        raise ValueError('invalid aligned source or scale')
    cam=BlockMeanCamera(scale)
    v,u=np.indices(anchor.shape[:2],dtype='f')
    radius=((u-256)/164.)**2+((v-277)/182.)**2
    mask=np.clip((1.-radius)*2.,0.,1.)
    mask=mask*mask*(3.-2.*mask)
    shade=cv2.GaussianBlur(source.astype('f'),(0,0),scale*.68)
    raw=cv2.GaussianBlur(anchor.astype('f'),(0,0),scale*.68)
    diff=source.astype('f')-anchor-(shade-raw)
    draft=np.clip(np.rint(anchor+mask[...,None]*diff),0,255).astype('uint8')
    return cam.project_smooth(cam.forward(anchor),draft)


def corner_mean(pic):
    """Mean of the four diagonal offset vectors used by the fixed gradient test."""
    from portrait_pose_control_1012 import WINDOWS,describe
    if pic.shape!=(512,512,3) or pic.dtype!=np.uint8:
        raise ValueError('expected a fully supported aligned face')
    g=describe(pic,np.ones((512,512),'f'))[0].astype('d')
    out=[]
    for x,y,w in WINDOWS:
        window=[]
        for dx in (-2,2):
            for dy in (-2,2):
                t=g[y-dy:y+88-dy,x-dx:x+w-dx].ravel()
                window.append(t/max(float(np.linalg.norm(t)),1.e-8))
        out.append(.5*np.mean(window,axis=0))
    return np.concatenate(out)


def capacity(vectors,threshold=.55):
    """Upper bound on full-support references one unit vector can cover.

    If k inner products reach t, the sum of those k reference vectors
    has squared norm at least (k*t)^2. Bound that squared norm above by
    summing the k largest row bounds on the Gram matrix of the subset.
    """
    x=np.asarray(vectors,dtype='d')
    if (x.ndim!=2 or not x.size or not np.isfinite(x).all() or
            not 0<threshold<=1 or np.max(np.linalg.norm(x,axis=1))>1.000001):
        raise ValueError('expected finite vectors in the unit ball')
    gram=x@x.T
    diag=gram.diagonal().copy()
    np.fill_diagonal(gram,-np.inf)
    tops=np.cumsum(np.column_stack([diag,np.sort(gram,axis=1)[:,::-1][:,:-1]]),axis=1)
    upper=np.sort(tops,axis=0)[::-1].cumsum(axis=0).diagonal()
    k=np.arange(1,len(x)+1)
    allowed=k[upper+1.e-9>=(k*threshold)**2]
    cap=int(allowed.max()) if len(allowed) else 0
    return dict(max_hits=cap,min_views=(len(x)+cap-1)//cap if cap else None,
                upper=upper.tolist(),threshold=float(threshold))


def generate(obs,decode):
    """Explore subcell edge locations with exact re-projection of every output."""
    if obs.shape not in ((16,16,3),(32,32,3)) or obs.dtype!=np.uint8:
        raise ValueError('expected a 16 or 32 pixel BGR thumbnail')
    scale=512//len(obs)
    cam=BlockMeanCamera(scale)
    raw=cv2.resize(obs,(512,512),interpolation=cv2.INTER_CUBIC)
    seed=cam.project_smooth(obs,raw)
    base=cam.project_smooth(obs,decode(seed))
    v,u=np.indices((512,512),dtype='f')
    grid=np.stack([u,v],axis=-1)
    y=cv2.cvtColor(seed,cv2.COLOR_BGR2GRAY).astype('f')
    gx,gy=[cv2.Sobel(y,-1,k,1-k,scale=.125) for k in (1,0)]
    normal=np.stack((gx,gy),-1)/np.sqrt(gx*gx+gy*gy+.4)[...,None]
    fields=[np.ones_like(y),np.tanh((v-295.)/32.),np.tanh((u-256.)/50.)]
    result=[base]
    for f in fields:
        for direction in (-1,1):
            delta=.46*scale*direction*f[...,None]*normal
            shift=cv2.remap(base,grid+delta,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT_101)
            probe=cam.project_smooth(obs,shift)
            # Expose a perturbed contour to the decoder, suppress isolated speckle.
            probe=cv2.GaussianBlur(probe,(0,0),scale*.14)
            result.append(cam.project_smooth(obs,decode(probe)))
    return np.stack(result)

def diverse_subset(vectors):
    """Find a subset giving a tighter necessary count. Not an optimality claim."""
    x=np.asarray(vectors,dtype='d')
    best=capacity(x)
    best['indices']=list(range(len(x)))
    gram=x@x.T
    indices=list(range(len(x)))
    for count in range(len(x)-1,1,-1):
        # Score each remaining reference by the mean of its strongest correlations.
        g=gram[np.ix_(indices,indices)]
        affinity=np.sort(g,axis=1)[:,::-1][:,:min(8,len(g))].mean(1)
        indices.pop(int(np.argmax(affinity)))
        cur=capacity(x[indices])
        if cur['min_views'] is not None and cur['min_views']>(best['min_views'] or 0):
            best=dict(cur,indices=indices.copy())
    return best