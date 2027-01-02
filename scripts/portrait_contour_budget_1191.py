"""Fit a bank of local linear portrait filters on other exposure sequences."""
import cv2
import numpy as np


def plane(pic):
    if pic.shape!=(512,512,3) or pic.dtype!=np.uint8:
        raise ValueError('Expected an aligned BGR8 portrait')
    return cv2.cvtColor(pic,cv2.COLOR_BGR2GRAY).astype('f')


def blur(a,s):
    return cv2.GaussianBlur(a,(0,0),s)


def channels(y):
    s = blur(y,1.6)
    return [cv2.Sobel(s,-1,j,1-j) for j in range(2)]+[y-blur(y,1.),blur(y,1.)-blur(y,2.5)]


def basis(y):
    fine = y-blur(y,3.)
    coarse = blur(y,2.)-blur(y,10.)
    # Include both displaced copies and contrast-dependent terms.
    for img,step in ((fine,2),(coarse,5)):
        energy = np.sqrt(blur(img**2,8.)+4.)
        for q in (img,6.*img/energy):
            pad = cv2.copyMakeBorder(q,step,step,step,step,cv2.BORDER_REFLECT_101)
            for dx in (-step,0,step):
                for dy in (-step,0,step):
                    yield pad[step-dy:step-dy+512,step-dx:step-dx+512]


def fit(raw,refs,valid):
    """Each training burst contributes one solution per captured frame."""
    y = plane(raw)
    if (refs.shape!=(4,512,512,3) or refs.dtype!=np.uint8
            or valid.shape!=y.shape or valid.dtype!=bool):
        raise ValueError('Expected four captures with a joint mask')
    valid = cv2.erode(valid.astype('u1'),np.ones((33,33),'u1')).astype(bool)
    region = np.zeros_like(valid)
    region[190:418:2,128:384:2] = True
    mask = valid & region
    if mask.sum()<500:
        raise ValueError('Insufficient support')
    design = np.stack([np.stack([c[mask] for c in channels(q)]) for q in basis(y)],-1)
    base = channels(blur(y,10.))
    target = [channels(plane(p)) for p in refs]
    gram = np.zeros((36,36))
    rhs = np.zeros((36,4))
    for k,weight in enumerate((.35,.35,.12,.18)):
        x = design[k].astype(float)
        z = np.stack([t[k][mask] for t in target],1)
        if k<2:
            # Average alignment uncertainty for contours, keep actual phase for texture.
            z = np.mean([np.stack([np.roll(t[k],(i,j),(0,1))[mask]
                         for t in target],1) for i in (-2,0,2) for j in (-2,0,2)],0)
        z = z-base[k][mask,None]
        scale = weight/max(1.,np.sum(z*z)/4.)
        gram += scale*(x.T@x)
        rhs += scale*(x.T@z)
    reg = max(1.e-7,np.trace(gram)/36*.003)
    return np.linalg.solve(gram+reg*np.eye(36),rhs).T


def predict(raw,bank,modes=3):
    """Principal directions are defined in the current image, not coefficient space."""
    y = plane(raw)
    if (bank.ndim!=2 or bank.shape[1]!=36 or not np.isfinite(bank).all()
            or not 1<=modes<min(36,len(bank))):
        raise ValueError('Invalid trained filters or mode count')
    x = np.stack(list(basis(y)),axis=-1)
    mean = bank.mean(0)
    centered = bank-mean
    a = x[190:418:3,128:384:3].reshape(-1,36)@centered.T
    _,_,v = np.linalg.svd(a,full_matrices=False)
    axes = (v[:modes]@centered)/np.sqrt(len(bank)-1)
    coeff = np.concatenate([mean[None],mean+2*axes,mean-2*axes])
    delta = x@coeff.astype('f').T
    result = []
    for p in np.moveaxis(delta,-1,0):
        for gain in (1.,1.65):
            change = blur(y,10.)-y+p+(gain-1.)*(p-blur(p,2.5))
            result.append(np.clip(np.rint(raw.astype('f')+change[...,None]),0,255).astype('u1'))
    return np.stack(result)

def balance(raw,base):
    """Transfer measured edges to the learned contour with two contrast budgets."""
    y = plane(raw)
    a = plane(base)
    high = y-blur(y,1.55)
    # Reintroduce fine contrast independently from the broad facial structure.
    coarse = blur(a,1.25)
    detail = a-coarse
    result = []
    for amount in (1.35,1.85):
        structure = coarse+(amount-1)*(coarse-blur(coarse,10.))
        for mix in (.9,1.55):
            delta = structure+mix*high+.85*detail-y
            result.append(np.clip(np.rint(raw.astype('f')+delta[...,None]),0,255).astype('u1'))
    return np.stack(result)