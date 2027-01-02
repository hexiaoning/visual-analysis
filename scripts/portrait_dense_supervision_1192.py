"""Single-frame edge-conditioned regression. Dense registration only for training."""
import cv2
import numpy as np
from portrait_contour_budget_1191 import plane, blur, basis
from portrait_flow_transfer_1185 import flow


def registration(raw, target):
    """Forward/backward agreement discounts unreliable local displacements."""
    plane(raw)
    plane(target)
    f,g = flow(raw,target),flow(target,raw)
    y,x = np.indices(f.shape[:2],dtype='f')
    back = cv2.remap(g,x+f[...,0],y+f[...,1],cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)
    reliability = 1./(1.+np.sum((f+back)**2,axis=2)/9.)
    return blur(f*reliability[...,None],5.)/(blur(reliability,5.)+.08)[...,None]


def warp(target,field):
    plane(target)
    if field.shape!=(512,512,2) or not np.isfinite(field).all():
        raise ValueError('Invalid registration')
    y,x = np.indices(field.shape[:2],dtype='f')
    return cv2.remap(target,x+field[:,:,0].astype('f'),y+field[:,:,1].astype('f'),
                     cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT_101)


def gates(y):
    """Four continuous orientation weights and a low-contrast fallback."""
    g = blur(y,1.6)
    dx,dy = [cv2.Sobel(g,-1,k,1-k,scale=.125) for k in (1,0)]
    a,b,c = [blur(t,5.) for t in (dx*dx,dy*dy,dx*dy)]
    responses = np.stack([a,b,(a+b)*.5+c,(a+b)*.5-c],axis=2)
    v = np.maximum(0.,responses)**3
    v = np.dstack([v,np.full(y.shape,.5,'f')])
    return v/v.sum(2,keepdims=True)


def fit_one(raw,refs,mask):
    """Compare zero, shared, and independent registration on identical inputs."""
    y = plane(raw)
    if refs.shape!=(4,512,512,3) or refs.dtype!=np.uint8 or mask.dtype!=bool or mask.shape!=y.shape:
        raise ValueError('Expected four captures and joint support')
    keep = cv2.erode(mask.astype('u1'),np.ones((49,49),'u1')).astype(bool)
    crop = np.zeros_like(mask)
    crop[164:430:2,112:400:2]=True
    keep &= crop
    if keep.sum()<1500:
        raise ValueError('Insufficient training area')
    fields = np.stack([registration(raw,q) for q in refs])
    common = np.median(fields,axis=0)
    target = []
    for block in (refs,[warp(q,common) for q in refs],
                  [warp(q,f) for q,f in zip(refs,fields)]):
        for q in block:
            p = plane(q)
            target.append((p-blur(p,10.))[keep])
    z = np.stack(target,1).astype(float)
    base = np.stack([q[keep] for q in basis(y)],1).astype(float)
    weights = gates(y)[keep]
    filters = []
    for w in weights.T:
        # Retain a small shared contribution where the orientation is rare.
        a = (base*(.025+w[:,None])).T
        gram = a@base
        reg = .001*np.trace(gram)/len(gram)+1.e-6
        filters.append(np.linalg.solve(gram+reg*np.eye(len(gram)),a@z).T)
    bank = np.stack(filters,axis=1).reshape(3,4,5,36)
    return bank,np.percentile(np.linalg.norm(fields[:,keep],axis=-1),[50,95])


def generate(raw,bank):
    """Sample paired filter directions defined by responses on this one image."""
    y = plane(raw)
    if (bank.ndim!=3 or bank.shape[1:]!=(5,36) or len(bank)<4
            or not np.isfinite(bank).all()):
        raise ValueError('Expected learned orientation filters')
    g = gates(y)
    base = np.stack(list(basis(y)),axis=-1)
    sl = np.s_[180:423:4,120:392:4]
    center = bank.mean(0)
    delta = bank-center
    a = np.einsum('ijk,ijl,nlk->ijn',base[sl],g[sl],delta,optimize=True)
    _,_,v = np.linalg.svd(a.reshape(-1,len(bank)),full_matrices=False)
    axes = np.einsum('mn,nlk->mlk',v[:3],delta)/np.sqrt(len(bank)-1)
    coef = np.concatenate([center[None],center+2*axes,center-2*axes]).astype('f')
    output = np.zeros((*y.shape,len(coef)),'f')
    for j in range(5):
        output += (base@coef[:,j,:].T)*g[:,:,j,None]
    low = blur(y,10.)
    result = []
    for d in np.moveaxis(output,-1,0):
        for strength in (0.,1.):
            change = low-y+1.45*d+strength*(y-blur(y,1.65))
            result.append(np.clip(np.rint(raw.astype('f')+change[...,None]),0,255).astype('u1'))
    return np.stack(result)

def decoded(raw,bank,decode):
    """Filter the periodic carrier before fitting image-specific directions."""
    from portrait_camera_979 import condition
    from portrait_contour_969 import screen_route
    plane(raw)
    clean,_,_ = screen_route(raw)
    pool = generate(clean,bank)
    # Use the lower-gain variants at the mean and the two extremes of the first axis.
    return np.stack([decode(condition(x,False)) for x in (clean,pool[0],pool[2],pool[8])])


def replay_first(report):
    """Prefer input consistency among individually acceptable clear candidates."""
    from portrait_display_probes_1115 import select
    rows = report['rows']
    eligible = [j for j,row in enumerate(rows) if select([row],[])]
    if not eligible:
        return []
    best = max(eligible,key=lambda j:rows[j]['match'])
    links = {tuple(sorted(p)) for p in report['links']}
    keep = [best]
    for j in select(rows,report['links']):
        if j!=best and all(tuple(sorted((j,k))) in links for k in keep):
            keep.append(j)
    return keep

def visible_regions(support):
    """Check original source coverage before ranking any aligned crop."""
    from portrait_pose_control_1012 import WINDOWS
    if support.shape!=(512,512) or not np.isfinite(support).all():
        raise ValueError('Expected a finite aligned coverage mask')
    keep = cv2.erode((support==1).astype('u1'),np.ones((29,29),'u1'),
                     borderType=cv2.BORDER_CONSTANT,borderValue=0)
    return [float(keep[y:y+88,x:x+w].mean()) for x,y,w in WINDOWS]


def select_visible(report,support):
    if min(visible_regions(support))<.5:
        return []
    return replay_first(report)