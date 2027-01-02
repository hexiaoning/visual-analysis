"""Reconcile a sequence of portrait hypotheses with contours in one observation."""
import cv2
import numpy as np


def gray(x):
    return cv2.cvtColor(x,cv2.COLOR_BGR2GRAY).astype('f')


def smooth(y,sigma):
    return cv2.GaussianBlur(y,(0,0),sigma)


def constraints(observed,center):
    """Fit a smooth displacement to gradient patches, retaining weakly observed areas."""
    if observed.shape != (512,512) or center.shape!=observed.shape:
        raise ValueError("expected aligned planes")
    def grad(q):
        q = smooth(q.astype('f'),3.5)
        return np.stack([cv2.Sobel(q,-1,k,1-k) for k in (0,1)],-1)
    a,b = grad(observed),grad(center)
    votes = np.zeros((17,17,3),'f')
    for j in range(2,15):
        for i in range(2,15):
            y,x = 32*j,32*i
            patch = a[y-32:y+32,x-32:x+32]
            if np.mean(patch**2)<.25:
                continue
            box = b[y-48:y+48,x-48:x+48]
            corr = cv2.matchTemplate(box,patch,cv2.TM_CCORR_NORMED)
            dy,dx = np.indices(corr.shape)-16
            scores = corr-.00035*(dy**2+dx**2)
            k = np.unravel_index(scores.argmax(),scores.shape)
            weight = max(0.,scores[k]-.25)**2
            votes[j,i] = np.float32([dx[k],dy[k],1])*weight
    m = smooth(votes,.78)
    field = m[:,:,:2]/(.012+m[:,:,2:])
    return cv2.resize(field,(544,544),interpolation=cv2.INTER_CUBIC)[16:528,16:528]


def correct(raw,frames):
    if (raw.dtype!=np.uint8 or raw.shape!=(512,512,3) or
            frames.shape!=(7,*raw.shape) or frames.dtype!=np.uint8):
        raise ValueError("expected BGR observation and seven predictions")
    y = gray(raw)
    center = np.mean([gray(q) for q in frames],axis=0)
    flow = constraints(y,center)
    grid = np.indices(y.shape,dtype='f')[::-1].transpose(1,2,0)
    output = []
    for k in (0,3,6):
        p = gray(frames[k])
        for strength in (.65,1.25):
            a = cv2.remap(p,grid+strength*flow,None,cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REFLECT101)
            # Steer high frequencies with raw edges only where orientations agree.
            u,v = a-smooth(a,2.),y-smooth(y,2.)
            agreement = smooth(u*v,4)/np.sqrt((smooth(u*u,4)+.25)*(smooth(v*v,4)+.25))
            gate = np.clip(agreement,0.,1.)
            detail = gate*(1.75*v-.25*u)+.25*u
            base = a+.55*smooth(y-a,6.)
            candidate = raw.astype('f')+(base+detail-y)[...,None]
            output.append(np.clip(np.rint(candidate),0,255).astype('u1'))
    return np.stack(output),flow


def dense(raw,frames):
    """Anchor common flow to the observation and preserve some within-sequence motion."""
    if (raw.dtype!=np.uint8 or raw.shape!=(512,512,3) or
            frames.shape!=(7,*raw.shape) or frames.dtype!=np.uint8):
        raise ValueError("expected BGR observation and seven predictions")
    source = smooth(cv2.cvtColor(raw,6),1.5)
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    grid = np.indices(source.shape,dtype='f')[::-1].transpose(1,2,0)
    def displacement(q):
        field = smooth(dis.calc(source,smooth(cv2.cvtColor(q,6),1.5),None),4.)
        field *= np.minimum(1.,16./np.maximum(np.linalg.norm(field,axis=2),.01))[...,None]
        return field
    common = displacement(frames[3])
    result = []
    for k in (0,3,6):
        local = displacement(frames[k])
        for strength in ((1.,) if k==3 else (.5,1.)):
            field = common+(local-common)*strength
            q = cv2.remap(frames[k],grid+field,None,cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)
            y = gray(q)
            obs = gray(raw)
            a = obs-smooth(obs,2.)
            b = y-smooth(y,2.)
            result.extend([q,np.clip(np.rint(q.astype('f')+(.85*a+.22*b)[...,None]),
                                     0,255).astype('u1')])
    return np.stack(result)