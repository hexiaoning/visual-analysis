"""Cross-view hypotheses from two decodes of a single measured thumbnail."""
import cv2
import numpy as np
from portrait_motion_posterior_1165 import Motion
from portrait_feature_fidelity_1051 import camera_for


def merge(obs, left, right):
    """Smoothly favor locally reliable edges while keeping complementary hypotheses."""
    cam = camera_for(obs)
    if not all(cam.contains(obs,x) for x in (left,right)):
        raise ValueError("inconsistent inputs")
    def energy(x):
        y = cv2.cvtColor(x,cv2.COLOR_BGR2GRAY).astype('f')
        band = y-cv2.GaussianBlur(y,(0,0),3.)
        return cv2.GaussianBlur(band**2,(0,0),7.)+4
    # Use a smooth partition so there are no hard seams across the eye or lip.
    weight = .5+.45*np.tanh(1.5*np.log(energy(right)/energy(left)))
    a,b = left.astype('f'),right.astype('f')
    def mix(t):
        pic = np.rint(a+t[...,None]*(b-a)).clip(0,255).astype('u1')
        return cam.project_smooth(obs,pic)
    return mix(weight),mix(1-weight)


def bank(obs, first, second):
    cam = camera_for(obs)
    baseline = cam.project_smooth(obs,first)
    a,b = [Motion(obs,pic).calibrated() for pic in (first,second)]
    fused,other = merge(obs,a,b)
    # A pair of extrapolated shapes emphasizes disagreements instead of averaging them.
    extras = []
    for src,dst in [(a,b),(b,a)]:
        delta = src.astype('f')-dst
        contrast = cv2.GaussianBlur(delta,(0,0),1.2)-cv2.GaussianBlur(delta,(0,0),7.)
        x = np.rint(src+.45*contrast).clip(0,255).astype('u1')
        extras.append(cam.project_smooth(obs,x))
    return np.stack([baseline,a,b,fused,other,*extras])


def select(obs, pics, quality, vectors):
    """Choose the representative before suppressing similar shapes."""
    from portrait_patch_posterior_1142 import patches, disagreement
    camera_for(obs)
    if (len(pics)!=7 or len(quality)!=7 or vectors.ndim!=2 or len(vectors)!=7
            or not np.isfinite(quality).all() or not np.isfinite(vectors).all()
            or not np.allclose(np.linalg.norm(vectors,axis=1),1.,atol=1e-4)):
        raise ValueError('expected seven quality scores and unit embeddings')
    sim = vectors@vectors[1]
    priority = [3,1,2,0,4,5,6] if len(obs)==64 else [1,2,3,0,4,5,6]
    ids = []
    codes = []
    for j in priority:
        if quality[j]<=0 or sim[j]<.78 or (j==3 and quality[j]<.60*quality[1]):
            continue
        x = patches(pics[j])
        if all(disagreement(x,y)>.30 for y in codes):
            ids.append(j)
            codes.append(x)
    return ids