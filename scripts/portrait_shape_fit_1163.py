"""Fit eye and lip shape on observed block averages before detail transfer."""
import cv2
import numpy as np
from portrait_contour_library_1159 import REGIONS
from portrait_feature_fidelity_1051 import camera_for


def fit(template, target, origin):
    """Subpixel shifts, width, opening, tilt and arch with a damped image Jacobian."""
    h,w = target.shape
    if (template.ndim != 2 or template.dtype != np.uint8 or (w,h) not in ((8,5),(10,6),(16,10),(20,12))
            or not np.isfinite(target).all()):
        raise ValueError('invalid template or measured crop')
    pitch = 8 if w>=16 else 16
    v,u = np.indices((pitch*h,pitch*w),dtype='f')
    a,b = (u+.5)/(.5*pitch*w)-1,(v+.5)/(.5*pitch*h)-1
    one = np.ones_like(a)
    zero = np.zeros_like(a)
    dx = np.stack([4*one,zero,7*a,zero,zero,zero])
    dy = np.stack([zero,4*one,zero,9*b,6*a,5*(1-2*a*a)])
    u += origin[0]
    v += origin[1]
    def area(x):
        return cv2.resize(x,(w,h),interpolation=cv2.INTER_AREA).ravel()
    goal = target.astype('f').ravel()
    goal -= goal.mean()
    norm = max(float(np.linalg.norm(goal)),10.)
    goal /= norm
    def sample(p, interp=cv2.INTER_LINEAR):
        return cv2.remap(template,u+np.einsum('k,kij->ij',p,dx),
                         v+np.einsum('k,kij->ij',p,dy),interp,
                         borderMode=cv2.BORDER_REFLECT_101).astype('f')
    def loss(p):
        image = sample(p)
        y = area(image)
        y -= y.mean()
        mag = max(10.,float(np.linalg.norm(y)))
        y /= mag
        r = y-goal
        return float(r@r+.012*(p@p)),image,r,y,mag
    p = np.zeros(6,'f')
    state = loss(p)
    before = state[0]
    for _ in range(5):
        value,image,r,y,mag = state
        gx,gy = [cv2.Sobel(image,-1,k,1-k,scale=.125) for k in (1,0)]
        jac = np.stack([area(gx*x+gy*z) for x,z in zip(dx,dy)],axis=1)
        jac -= jac.mean(0)
        jac = (jac-np.outer(y,y@jac))/mag
        step = np.linalg.solve(jac.T@jac+.025*np.eye(6),jac.T@r+.012*p)
        for scale in (1.,.5,.25):
            trial = np.clip(p-scale*step,-1.4,1.4).astype('f')
            updated = loss(trial)
            if updated[0]<value:
                p,state = trial,updated
                break
        else:
            break
    return sample(p,cv2.INTER_CUBIC),p,before,state[0]


def proposals(obs, base, library, codes, strengths=(.57,.85)):
    cam = camera_for(obs)
    if (len(codes)!=3 or not cam.contains(obs,base) or not strengths
            or not all(0<=s<=1 for s in strengths)):
        raise ValueError('invalid sources, base or strengths')
    gray = cv2.cvtColor(obs,cv2.COLOR_BGR2GRAY)
    drafts = [base.copy() for _ in strengths]
    diagnostics = []
    for (x,y,w,h),(index,flip,dx,dy) in zip(REGIONS,codes):
        source = library[index]
        if flip:
            source = source[:,::-1]
        ratio = len(obs)//32
        target = gray[ratio*y:ratio*(y+h),ratio*x:ratio*(x+w)]
        fitted,p,start,end = fit(source,target,(16*x-64+dx,16*y-128+dy))
        diagnostics.append([start,end,*p.tolist()])
        box = np.s_[16*y:16*(y+h),16*x:16*(x+w)]
        lum = cv2.cvtColor(base[box],cv2.COLOR_BGR2GRAY).astype('f')
        def scale(t):
            return cv2.resize(t,(w*ratio,h*ratio),interpolation=cv2.INTER_AREA).std()+4
        def detail(t):
            return t-cv2.GaussianBlur(t,(0,0),6./ratio)
        v,u = np.indices(lum.shape,dtype='f')
        edge = np.minimum.reduce([v,u,h*16-1-v,w*16-1-u])
        mask = .5-.5*np.cos(np.pi*np.minimum(edge/15.,1.))
        change = mask*(np.clip(scale(lum)/scale(fitted),.55,1.7)*detail(fitted)-detail(lum))
        for s,draft in zip(strengths,drafts):
            draft[box] = np.rint(base[box]+s*change[...,None]).clip(0,255)
    return [cam.project_smooth(obs,d) for d in drafts],diagnostics

def shortlist(bank, quality, similarity, limit=6):
    """Prioritize agreement with the generated anchor, suppress similar appearances."""
    from portrait_patch_posterior_1142 import patches, disagreement
    if (len(bank)!=len(quality) or len(bank)!=len(similarity) or limit<1
            or not np.isfinite([quality,similarity]).all()):
        raise ValueError('invalid scores or limit')
    chosen = []
    codes = []
    for j in np.argsort(-np.asarray(similarity),kind='stable'):
        if quality[j]<=0 or similarity[j]<.78:
            continue
        p = patches(bank[j])
        if all(disagreement(p,other)>.30 for other in codes):
            codes.append(p)
            chosen.append(int(j))
            if len(chosen)==limit:
                break
    return chosen