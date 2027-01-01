"""Reconstruct several exact integer block-mean preimages from one thumbnail."""
import cv2
import numpy as np

from portrait_preimage import BlockMeanCamera


def camera_for(obs):
    if obs.dtype != np.uint8 or obs.shape not in ((32,32,3),(64,64,3)):
        raise ValueError('expected one 32 or 64 pixel square BGR8 observation')
    return BlockMeanCamera(512//len(obs))


def phase_input(obs, side):
    """Bias the location of transitions inside a cell, preserving observed means."""
    cam = camera_for(obs)
    if side not in (-1,0,1):
        raise ValueError('expected phase -1, 0 or 1')
    a = cv2.resize(obs.astype('f'),(512,512),interpolation=cv2.INTER_CUBIC)
    if side:
        y = cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
        dx,dy = [cv2.Sobel(y,-1,k,1-k,scale=.125) for k in (1,0)]
        mag = np.sqrt(dx*dx+dy*dy+.25)
        # Opposite hypotheses bend the eye and mouth edges in opposite senses.
        v,u = np.indices(y.shape,dtype='f')
        bias = np.tanh((v-290.)/30.)
        shift = .42*cam.scale*side*bias/mag
        a = cv2.remap(a,u+shift*dx,v+shift*dy,cv2.INTER_CUBIC,
                      borderMode=cv2.BORDER_REFLECT_101)
    x = np.clip(np.rint(a),0,255).astype('uint8')
    return cam.project_smooth(obs,x)


def bank(obs, decode):
    cam = camera_for(obs)
    pics = []
    for side in (0,1,-1):
        a = phase_input(obs,side)
        x = cv2.flip(decode(cv2.flip(a,1)),1) if side<0 else decode(a)
        pics.extend([x,cam.project_smooth(obs,x)])
    return np.stack(pics)


def exact_screen(obs, pics, cal, detect):
    from portrait_exposure_replay_1038 import screen
    cam = camera_for(obs)
    if not all(cam.contains(obs,x) for x in pics):
        raise ValueError('inconsistent observation')
    raw = cv2.resize(obs,(512,512),interpolation=cv2.INTER_CUBIC)
    return screen(raw,pics,cal,detect,shape_cutoff=.16)


def symmetric_gradient(left, right):
    """Average two-sided neighborhood gradients before normalization, with a common mask."""
    from portrait_pose_control_1012 import WINDOWS
    a,_,m = left
    b,_,n = right
    keep = cv2.erode((m & n).astype('uint8'), np.ones((5,5),'uint8')).astype(bool)
    values = []
    for x,y,w in WINDOWS:
        roi = np.s_[y:y+88,x:x+w]
        mask = keep[roi]
        if not mask.any():
            return None
        def smooth(g):
            t = g[y-2:y+90,x-2:x+w+2]
            return cv2.GaussianBlur(t,(5,5),1.25)[2:-2,2:-2][mask].ravel()
        u,v = smooth(a),smooth(b)
        scale = float(np.linalg.norm(u))*float(np.linalg.norm(v))
        if scale < 1.e-7:
            return None
        values.append(float(np.clip(float(u@v)/scale,-1.,1.)))
    return values


def checks(left, right, similarity):
    """Keep legacy score separate. Added per-region check limits local substitutions."""
    from portrait_pose_control_1012 import compare
    original = compare(left,right)
    scores = symmetric_gradient(left,right)
    ok = bool(original and original['detail'] and similarity>=.4)
    old = bool(ok and original['g']>=.55)
    avg = bool(ok and scores and np.mean(scores)>=.55)
    guarded = bool(avg and min(scores)>=.35)
    return dict(old=old, avg=avg, guarded=guarded, scores=scores,
                similarity=float(similarity), detail=bool(original and original['detail']))


def eyelid(x, y, offset, tilt, arch, width):
    return np.exp(-.5*((y-offset-tilt*x-arch*(1.-(x/33.)**2))/width)**2
                  -.5*(x/27.)**4)


def fit_line(obs, cx, cy):
    """Fit an integrated dark arc against an affine skin brightness field."""
    scale = camera_for(obs).scale
    u,v = np.meshgrid(np.arange(len(obs)),np.arange(len(obs)))
    dx,dy = (u+.5)*scale-cx,(v+.5)*scale-cy
    zone = (abs(dx)<=46)&(abs(dy)<=29)
    x,y = dx[zone].astype('f'),dy[zone].astype('f')
    z = cv2.cvtColor(obs,cv2.COLOR_BGR2GRAY)[zone].astype('f')
    basis = np.stack([np.ones_like(x),x,y],axis=1)
    q = np.eye(len(x))-basis@np.linalg.pinv(basis)
    target = q@z
    delta = np.arange(.5,scale,2,dtype='f')-scale*.5+.5
    fine_x = x[:,None,None]+delta[:,None]
    fine_y = y[:,None,None]+delta[None,:]
    best = None
    for tilt in (-.18,0.,.18):
        for arch in (-3.,3.):
            for offset in range(-14,15,2):
                trace = eyelid(fine_x,fine_y,offset,tilt,arch,3.5).mean((1,2))
                a = q@trace
                amp = np.clip(-(target@a)/(a@a+.05),0.,105.)
                error = float(np.mean((target+a*amp)**2))
                if best is None or error<best[0]:
                    best = (error,offset,tilt,arch,float(amp))
    return best[1:]


def closed_view(obs, decode):
    """Generate a competing closed-lid explanation without changing the block means."""
    cam = camera_for(obs)
    base = phase_input(obs,0).astype('f')
    y,x = np.indices((512,512),dtype='f')
    for cx in (193,319):
        off,tilt,arch,amp = fit_line(obs,cx,240)
        edge = eyelid(x-cx,y-240,off,tilt,arch,2.1)
        base -= (np.clip(amp*1.7,32.,95.)*edge)[...,None]
    seed = cam.project_smooth(obs,np.clip(np.rint(base),0,255).astype('uint8'))
    generated = decode(seed)
    return cam.project_smooth(obs,generated)


def design(obs):
    if camera_for(obs).scale!=8:
        raise ValueError('this filter requires a 64px thumbnail')
    z = cv2.cvtColor(obs,cv2.COLOR_BGR2GRAY).astype('f')
    tiles = np.lib.stride_tricks.sliding_window_view(np.pad(z,3,mode='reflect'),(7,7))
    tiles = tiles.reshape(4096,49)-z.reshape(-1,1)
    v = tiles.reshape(-1,7,7)[:,2:5,2:5].reshape(-1,9)
    scale = np.sqrt(np.mean(v*v,axis=1,keepdims=True)+36.)
    z = v/scale
    # Separate edge polarity and curvature without using absolute brightness.
    coding = np.concatenate([np.ones_like(scale),z,np.abs(z)],1)
    a = tiles[:,np.arange(49)!=24]
    local = v[:,np.arange(9)!=4]
    return np.concatenate([a,(coding[:,1:,None]*local[:,None,:]).reshape(len(a),-1)],1)/scale,scale


def fit_blocks(examples):
    gram = None
    for obs, target in examples:
        x,scale = design(obs)
        gray = cv2.cvtColor(target,cv2.COLOR_BGR2GRAY).astype('f')
        y = gray.reshape(64,8,64,8).transpose(0,2,1,3).reshape(-1,64)
        y = (y-y.mean(1,keepdims=True))/scale
        rows = np.column_stack([x,y]).reshape(64,64,-1)[18:55,13:51].reshape(-1,256).astype('d')
        h = rows.T@rows
        gram = h if gram is None else gram+h
    if gram is None:
        raise ValueError('training examples required')
    a = gram[:192,:192]
    return np.linalg.solve(a+np.diag(.002*a.diagonal()+1.),gram[:192,192:]).astype('f')


def refine_blocks(obs, guide, weights):
    cam = camera_for(obs)
    if weights.shape!=(192,64) or not np.isfinite(weights).all():
        raise ValueError('invalid filter bank')
    x,scale = design(obs)
    delta = ((x@weights)*scale).reshape(64,64,8,8).transpose(0,2,1,3).reshape(512,512)
    gray = cv2.cvtColor(obs,cv2.COLOR_BGR2GRAY).astype('f')
    est = delta + cv2.resize(gray,(512,512),interpolation=cv2.INTER_NEAREST)
    color = cv2.resize(obs,(512,512),interpolation=cv2.INTER_CUBIC).astype('f')
    color += (est-cv2.cvtColor(color,cv2.COLOR_BGR2GRAY))[...,None]
    out = []
    for w in (0.,.25,.55):
        blend = color*(1.-w)+w*guide
        out.append(cam.project_smooth(obs,np.clip(np.rint(blend),0,255).astype('uint8')))
    return np.stack(out)


def edge_mix(obs, guide, weights):
    """Sharpen measured transitions while adding less synthetic high-frequency detail."""
    cam = camera_for(obs)
    fitted = refine_blocks(obs,guide,weights)[0].astype('f')
    residual = guide.astype('f')-fitted
    low = cv2.GaussianBlur(residual,(0,0),1.65)
    high = residual-low
    gray = cv2.cvtColor(fitted,cv2.COLOR_BGR2GRAY)
    boost = gray-cv2.GaussianBlur(gray,(0,0),1.8)
    out = []
    for amount in (.18,.32,.46):
        x = fitted+.48*low+amount*high+.55*boost[...,None]
        out.append(cam.project_smooth(obs,np.clip(np.rint(x),0,255).astype('uint8')))
    return np.stack(out)