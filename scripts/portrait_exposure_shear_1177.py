"""Transfer motion relative to the head, without transferring reference pixels."""
import cv2
import numpy as np
from portrait_shutter_consistency_1118 import track,estimate


def field(frames):
    """Training only. Regress inverse maps on time after removing translation."""
    displacement = track(frames)
    span = displacement[-1]-displacement[0]
    if np.linalg.norm(span)<6:
        return None
    gray = [cv2.cvtColor(pic,cv2.COLOR_BGR2GRAY) for pic in frames]
    y,x = np.indices((512,512),dtype='f')
    grid = np.stack((x,y),axis=-1)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    def sample(pic,shift):
        return cv2.remap(pic,grid+np.asarray(shift,'f'),None,cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_REFLECT101)
    registered = [sample(pic,s) for pic,s in zip(gray,displacement)]
    slope = np.zeros_like(grid)
    for i,z in enumerate(registered):
        if i==3:
            continue
        # Each displaced pixel reads its source in the middle frame.
        q = dis.calc(z,registered[3],None)
        q -= np.median(q[192:406:4,136:377:4],axis=(0,1))
        slope += q*((i-3)*7./28.)
    slope = cv2.resize(slope,(32,32),interpolation=cv2.INTER_AREA)
    slope = cv2.GaussianBlur(slope,(0,0),1.)
    return span*7./6.,slope


def transfer(example,velocity):
    span,relative = example
    v = np.asarray(velocity,dtype='f')
    if (v.shape!=(2,) or span.shape!=(2,) or relative.shape!=(32,32,2)
            or not np.isfinite([span,v]).all() or not np.isfinite(relative).all()
            or np.linalg.norm(span)<6 or np.linalg.norm(v)>80):
        raise ValueError('invalid trajectory')
    scale = v@span/(span@span)
    turn = (v[1]*span[0]-v[0]*span[1])/(span@span)
    q = relative@np.float32([[scale,turn],[-turn,scale]])
    q *= np.minimum(1.,18./np.maximum(np.linalg.norm(q,axis=2,keepdims=True),.01))
    return cv2.resize(q,(512,512),interpolation=cv2.INTER_CUBIC)


def recover(raw,velocity,relative,steps=8,taps=7):
    """Iteratively correct a central texture by approximate inverse-warp backprojection."""
    v = np.asarray(velocity,'f')
    if (raw.shape!=(512,512,3) or raw.dtype!=np.uint8 or v.shape!=(2,)
            or not np.isfinite(v).all() or np.linalg.norm(v)>80
            or relative.shape!=(512,512,2) or not np.isfinite(relative).all()
            or taps not in (7,15) or not 1<=steps<=30):
        raise ValueError('invalid exposure')
    y,x = np.indices((512,512),dtype='f')
    grid = np.stack((x,y),axis=2)
    def warp(z,coords):
        return cv2.remap(z,coords,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT101)
    forward,backward = [],[]
    for t in np.arange(-(taps//2),taps//2+1,dtype='f')/taps:
        forward.append(grid-t*v+t*warp(relative,grid-t*v))
        backward.append(grid+t*v-t*warp(relative,grid-t*relative))
    measured = cv2.cvtColor(raw.astype('f'),cv2.COLOR_BGR2GRAY)
    texture = measured.copy()
    def replay():
        return sum(warp(texture,g)for g in forward)/taps
    for _ in range(steps):
        residual = measured-replay()
        correction = sum(warp(residual,g)for g in backward)/taps
        texture += 1.25*correction+.018*(measured-texture)
    error = float(abs(measured-replay())[177:412,128:384].mean())
    # Shift colors along with the estimated luminance.
    center = raw.astype('f')+(texture-measured)[...,None]
    pics = [warp(center,grid+t*relative) for t in (-3./7.,0.,3./7.)]
    return np.rint(pics).clip(0,255).astype('u1'),error


def predict(raw,support,examples):
    if not examples:
        raise ValueError('need motion examples')
    out,diagnostics = [],[]
    for vx,vy,_ in estimate(raw,support,2):
        v = np.float32([vx,vy])
        ensemble = np.stack([transfer(e,v) for e in examples])
        mean = np.median(ensemble,axis=0)
        score = np.mean((ensemble[:,180:414,134:378]-mean[180:414,134:378])**2,axis=(1,2,3))
        for motion in (mean,ensemble[np.argmax(score)]):
            z,error = recover(raw,v,motion)
            out.extend(z)
            diagnostics.append([vx,vy,error])
    return np.stack(out),diagnostics


def endpoints(raw,support,examples,steps=20):
    """Bracket the strongest motion using training fields and two durations."""
    if not examples:
        raise ValueError('need motion examples')
    v = estimate(raw,support,2)[0,:2].astype('f')
    ensemble = np.stack([transfer(e,v) for e in examples])
    mid = np.median(ensemble,axis=0)
    # Select ordinary directional variation instead of maximizing warp size.
    centered = (ensemble-mid)[:,170:422:4,124:388:4].reshape(len(ensemble),-1)
    _,axes = np.linalg.eigh(centered@centered.T)
    axis = axes[:,-1]
    choices = [mid,ensemble[np.argmin(axis)],ensemble[np.argmax(axis)]]
    out,diagnostics = [],[]
    for scale in (1.,.85):
        for motion in choices:
            z,error = recover(raw,v*scale,scale*motion,steps)
            out.extend(z[::2])
            diagnostics.append([*map(float,v*scale),error])
    return np.stack(out),diagnostics


def continuous(raw,support,examples):
    """Approximate continuous integration, varying shutter duration and parallax."""
    if not examples:
        raise ValueError('need motion examples')
    v = estimate(raw,support,2)[0,:2].astype('f')
    motion = np.median(np.stack([transfer(e,v) for e in examples]),axis=0)
    out,diagnostics = [],[]
    for duration in (.90,1.,1.1):
        for scale in (.8,1.35):
            z,error = recover(raw,duration*v,scale*motion,8,15)
            out.extend(z[::2])
            diagnostics.append([duration,scale,error])
    return np.stack(out),diagnostics


def coherent(pics,report,diagnostics):
    """Choose one plausible shutter before looking for distinct hypotheses."""
    from portrait_exposure_replay_1038 import choose
    from portrait_complement_1117 import evidence
    from portrait_motion_phase_1176 import screen_score
    if (len(pics)!=12 or len(report['rows'])!=12 or np.shape(diagnostics)!=(4,3)
            or not np.isfinite(diagnostics).all() or np.min(np.asarray(diagnostics)[:,2])<0):
        raise ValueError('expected four motion paths with three predictions each')
    values = evidence([dict(r,periodicity=screen_score(x)) for r,x in zip(report['rows'],pics)])
    if all(v is None for v in values):
        return []
    score = [v-.03*np.log1p(diagnostics[j//3][2]) if v is not None else -np.inf
             for j,v in enumerate(values)]
    strong = int(np.argmax(score))
    # Each motion direction has two possible relative movement fields.
    eligible = [v if j//6==strong//6 and v>=score[strong]-.05 else None
                for j,v in enumerate(score)]
    return choose(eligible,report['links'])