"""Decode warped low-resolution evidence before imposing exact camera replay."""
import cv2
import numpy as np
from portrait_expression_pairs_1169 import BOX, independent
from portrait_feature_fidelity_1051 import camera_for
from portrait_motion_posterior_1165 import Motion


def fields():
    return [independent([angle]*3) for angle in (0.,np.pi)]


def decode_view(obs, field, restore):
    cam = camera_for(obs)
    if field.shape!=(304,352,2) or field.dtype!=np.float32 or not np.isfinite(field).all():
        raise ValueError('invalid deformation')
    raw = cv2.resize(obs,(512,512),interpolation=cv2.INTER_CUBIC)
    raw[BOX] = cv2.remap(raw[BOX],field,None,cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_REFLECT_101)
    prior = restore(raw)
    direct = cam.project_smooth(obs,prior)
    fitted = Motion(obs,prior).calibrated()
    return direct,fitted

def reconcile(obs, before, after):
    """Use generated edges where directions conflict, borrow sharper aligned detail."""
    cam = camera_for(obs)
    if not all(cam.contains(obs,x) for x in (before,after)):
        raise ValueError('inconsistent candidates')
    def gray(x):
        return cv2.cvtColor(x[BOX],cv2.COLOR_BGR2GRAY).astype('f')
    def gradient(y):
        y = cv2.GaussianBlur(y,(0,0),1.6)
        return np.stack([cv2.Sobel(y,-1,j,1-j,scale=.125) for j in (1,0)],-1)
    def dot(a,b):
        return cv2.boxFilter((a*b).sum(-1),-1,(11,11))
    a,b = gray(before),gray(after)
    u,v = gradient(a),gradient(b)
    aa,bb = dot(u,u),dot(v,v)
    agree = dot(u,v)/np.sqrt((aa+1.)*(bb+1.))
    w = np.clip((agree-.35)/.55,0,1)*np.clip(bb/(aa+bb+1.),0,.8)
    y,x = np.indices(a.shape,dtype='f')
    w *= np.minimum(1.,np.minimum.reduce([y,x,351-x,303-y])/32.)
    change = b-a
    change -= cv2.GaussianBlur(change,(0,0),6.)
    draft = before.copy()
    draft[BOX] = np.rint(draft[BOX]+(change*w)[...,None]).clip(0,255)
    return cam.project_smooth(obs,draft)

def choose(pics, quality, similarity):
    """Pick a separated pair even when both are close to a central proposal."""
    from portrait_patch_posterior_1142 import disagreement, patches
    if (len(pics)!=3 or len(quality)!=3 or len(similarity)!=3
            or not np.isfinite([quality,similarity]).all()):
        raise ValueError('expected three candidates and their scores')
    valid = [j for j in range(3) if quality[j]>0 and similarity[j]>=.78]
    if not valid:
        return []
    features = {j: patches(pics[j]) for j in valid}
    pairs = [(i,j) for i in valid for j in valid if i<j and
             disagreement(features[i],features[j])>.30]
    if not pairs:
        return valid[:1]
    return list(max(pairs,key=lambda p:(0 in p,min(quality[j] for j in p))))