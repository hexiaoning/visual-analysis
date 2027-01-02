"""Probe ambiguous face shading with two opposed pseudo-light directions."""
import cv2
import numpy as np
from portrait_feature_fidelity_1051 import camera_for
from portrait_motion_posterior_1165 import Motion
from portrait_patch_posterior_1142 import patches,disagreement


def light(obs,side):
    camera_for(obs)
    if side not in (-1,1):
        raise ValueError('expected opposed light directions')
    rgb = cv2.resize(obs.astype('f'),(512,512),interpolation=cv2.INTER_CUBIC)
    y = cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY)
    # The reflective component follows local contrast. The alternative
    # shading component follows signed transitions across the lips and lids.
    radius = 512/len(obs)
    a = cv2.GaussianBlur(y,(0,0),.32*radius)
    b = cv2.GaussianBlur(y,(0,0),1.35*radius)
    slope = cv2.Sobel(a,-1,0,1,scale=.125)+.35*cv2.Sobel(a,-1,1,0,scale=.125)
    normal = np.tanh(slope*radius/37.)
    v,u = np.indices(y.shape,dtype='f')
    window = np.exp(-.5*(((u-256)/154)**6+((v-295)/150)**6))
    offset = window*(side*26*normal+.45*(a-b))
    return np.rint(rgb+offset[...,None]).clip(0,255).astype('u1'),offset


def correct(obs,decoded,side):
    _,offset = light(obs,side)
    if decoded.shape!=(512,512,3) or decoded.dtype!=np.uint8:
        raise ValueError('invalid decoded face')
    restored = np.rint(decoded-offset[...,None]).clip(0,255).astype('u1')
    return Motion(obs,restored).calibrated()


def select(obs,pool,q,vectors):
    cam = camera_for(obs)
    if (len(pool)!=3 or len(q)!=3 or vectors.ndim!=2 or len(vectors)!=3
            or not np.isfinite(q).all() or not np.isfinite(vectors).all()
            or not np.allclose(np.linalg.norm(vectors,axis=1),1.,atol=1.e-4)
            or not all(cam.contains(obs,x) for x in pool)):
        raise ValueError('expected three replayable images with scores and unit vectors')
    sim = vectors@vectors[0]
    codes = [patches(x) for x in pool]
    ids = []
    for i in [0]+sorted([1,2],key=lambda j: -sim[j]):
        if q[i]>0 and sim[i]>=.78 and all(disagreement(codes[i],codes[j])>.30 for j in ids):
            ids.append(i)
    return ids


def consensus(obs,pool):
    """Fuse common signed edges and retain the anchor in disputed regions."""
    cam = camera_for(obs)
    if len(pool)!=3 or not all(cam.contains(obs,x) for x in pool):
        raise ValueError('expected three replayable images')
    def blur(z,r):
        return cv2.GaussianBlur(z,(0,0),r)
    def gray(x):
        return cv2.cvtColor(x.astype('f'),cv2.COLOR_BGR2GRAY)
    a,b,c = map(gray,pool)
    change = np.zeros_like(a)
    for low,high in [(0.,1.65),(1.65,4.8)]:
        base,left,right = [(blur(x,low) if low else x)-blur(x,high) for x in (a,b,c)]
        both = .5*(left+right)
        # Locally normalized agreement. Low signal or inconsistent polarity
        # does not justify replacing any structure.
        conf = np.clip(2*blur(left*right,5.)/(blur(left**2+right**2,5.)+6.),0.,1.)
        energy = blur(.5*(left**2+right**2),5.)
        gain = np.clip(np.sqrt((energy+4.)/(blur(both**2,5.)+4.)),1.,1.35)
        change += conf*(gain*both-base)
    draft = np.rint(pool[0]+change[...,None]).clip(0,255).astype('u1')
    return cam.project_smooth(obs,draft)


def reconstruct(obs,decode,model):
    """Use the same frozen pipeline at evaluation time, without any reference."""
    from portrait_context_ridge_1173 import render
    from portrait_blind_pairs_1166 import merge
    camera_for(obs)
    raw = cv2.resize(obs,(512,512),interpolation=cv2.INTER_CUBIC)
    anchor = Motion(obs,decode(raw)).calibrated()
    if len(obs)==64:
        shift = 512//len(obs)//3
        matrix = np.float32([[-1,0,511+shift],[0,1,-shift]])
        def warp(pic,m):
            return cv2.warpAffine(pic,m,(512,512),borderMode=cv2.BORDER_REFLECT_101)
        second = warp(decode(warp(raw,matrix)),cv2.invertAffineTransform(matrix))
        anchor = merge(obs,anchor,Motion(obs,second).calibrated())[0]
    pair = [correct(obs,decode(light(obs,s)[0]),s) for s in (-1,1)]
    shared = consensus(obs,[anchor,*pair])
    return anchor,render(obs,shared,model,.18)


def match_texture(obs,anchor,blend):
    """Restore lost high-band contrast without consulting a reference image."""
    cam = camera_for(obs)
    if not all(cam.contains(obs,x) for x in [anchor,blend]):
        raise ValueError('invalid texture inputs')
    def band(pic):
        a = cv2.cvtColor(pic.astype('f'),cv2.COLOR_BGR2GRAY)
        return a-cv2.GaussianBlur(a,(0,0),1.6)
    def rms(v):
        return np.sqrt(cv2.GaussianBlur(v*v,(0,0),7.)+1.)
    detail = band(blend)
    gain = np.clip(rms(band(anchor))/rms(detail),1.,1.6)
    y = blend+((gain-1.)*detail)[:,:,None]
    return cam.project_smooth(obs,np.rint(y).clip(0,255).astype('u1'))