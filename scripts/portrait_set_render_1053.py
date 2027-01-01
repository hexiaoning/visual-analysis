"""Render BGR output under the exact quantized thumbnail constraint."""
import cv2
import numpy as np

from portrait_feature_fidelity_1051 import camera_for


def render(obs, luma, gain=1.):
    cam = camera_for(obs)
    if luma.shape!=(4,512,512) or not np.isfinite(luma).all() or not 0<=gain<=4:
        raise ValueError('expected four finite luminance predictions and a gain in [0,4]')
    base = cv2.resize(obs.astype('f'),(512,512),interpolation=cv2.INTER_CUBIC)
    chroma = base-cv2.cvtColor(base,cv2.COLOR_BGR2GRAY)[...,None]
    mean = luma.mean(0)
    out = []
    for y in luma:
        v = mean+gain*(y-mean)
        a = np.clip(np.rint(chroma+v[...,None]),0,255).astype('uint8')
        out.append(cam.project_smooth(obs,a))
    return np.stack(out)


def decode_pair(obs,luma,decode):
    """Select two complementary structure maps and transfer multiscale detail."""
    from portrait_covering_1046 import preserve
    from itertools import combinations
    cam = camera_for(obs)
    raw = cv2.resize(obs,(512,512),interpolation=cv2.INTER_CUBIC)
    priors = render(obs,luma,1.2)
    def distance(ij):
        i,j = ij
        a = cv2.GaussianBlur(luma[i]-luma[j],(0,0),2.)
        scores = [np.mean(a[y-30:y+30,x-48:x+48]**2)
                  for x,y in ((193,240),(319,240),(256,315),(256,371))]
        return sorted(scores)[-2]
    pair = max(combinations(range(4),2),key=distance)
    out = []
    for j in pair:
        source = priors[j].astype('f')
        decoded = decode(priors[j]).astype('f')
        diff = decoded-source
        smooth = cv2.GaussianBlur(diff,(0,0),1.85)
        for mid,fine in ((.36,.24),(.8,.85)):
            enhanced = source+mid*smooth+fine*(diff-smooth)
            out.append(np.clip(np.rint(enhanced),0,255).astype('uint8'))
    return np.stack([cam.project_smooth(obs,x) for x in preserve(raw,np.stack(out))]),pair


def shared_band(obs, luma, decoded):
    """Keep all four structural predictions. Average the two fine texture residuals."""
    cam=camera_for(obs)
    if decoded.shape!=(4,512,512,3) or not all(cam.contains(obs,x) for x in decoded):
        raise ValueError('expected four projected views')
    avg = .5*(decoded[1].astype('f')+decoded[3].astype('f'))
    y = cv2.cvtColor(avg,cv2.COLOR_BGR2GRAY)
    fine = y-cv2.GaussianBlur(y,(0,0),1.35)
    out=[]
    for src in render(obs,luma):
        z=cv2.cvtColor(src,cv2.COLOR_BGR2GRAY).astype('f')
        delta = z-cv2.GaussianBlur(z,(0,0),1.35)
        # Add only the decoder component not already explained by measured detail.
        def pool(v):
            return cv2.GaussianBlur(v,(0,0),5.)
        beta = np.clip(pool(fine*delta)/(pool(delta*delta)+.08),0.,1.5)
        residual = .44*delta+.5*(fine-beta*delta)
        rgb=np.clip(np.rint(src+residual[...,None]),0,255).astype('uint8')
        out.append(cam.project_smooth(obs,rgb))
    return np.stack(out)