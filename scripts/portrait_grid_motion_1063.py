"""Blind demodulation of a narrow screen lattice before local motion analysis."""
import numpy as np
import cv2


def carriers(gray):
    """Find isolated high frequency carriers in cycles per 512px crop."""
    w = np.hanning(512)
    energy = np.abs(np.fft.fftshift(np.fft.fft2(gray * np.outer(w,w))))
    v,u = np.indices(energy.shape)-256
    r = np.hypot(v,u)
    valid = (r>=62)&(r<=201)&((v>0)|((v==0)&(u>0)))
    # Both signs of a peak are one carrier. Reject peaks from broadband edges.
    smooth = cv2.GaussianBlur(energy,(0,0),6.)
    strength = np.where(valid & (energy>12*(smooth+1)),energy,0)
    peaks = []
    for _ in range(4):
        j,i = np.unravel_index(strength.argmax(),strength.shape)
        if strength[j,i]<.008*w.sum()**2:
            break
        a,b = int(u[j,i]),int(v[j,i])
        peaks.append((a,b))
        strength[(np.hypot(u-a,v-b)<20)|(np.hypot(u+a,v+b)<20)] = 0
    return peaks


def demodulate(frame):
    if frame.shape != (512,512,3) or frame.dtype != np.uint8:
        raise ValueError("expected a 512px BGR8 crop")
    y = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY).astype('f')
    dc = cv2.GaussianBlur(y,(0,0),3.)
    peaks = carriers((y-dc)/np.maximum(dc,24.))
    v,u = np.indices(y.shape,dtype='f')
    total = np.zeros_like(y)
    accepted = []
    for a,b in peaks:
        angle = (2*np.pi/512)*(a*u+b*v)
        wave = np.stack([np.cos(angle),np.sin(angle)],-1)
        # Estimate local amplitude and phase against the actual image brightness.
        def avg(z):
            return cv2.GaussianBlur(z,(0,0),10.)
        iq = 2*avg((y-dc)[...,None]*wave)/np.maximum(avg(dc),18.)[...,None]
        if np.median(np.linalg.norm(iq,axis=-1)) < .035:
            continue
        total += (wave*iq).sum(-1)
        accepted.append((a,b))
    if not accepted:
        return frame.copy(), []
    return np.rint(frame/(1+np.clip(total,-.55,.55))[...,None]).clip(0,255).astype('uint8'), accepted


def recover(frame):
    from portrait_local_shutter_1062 import hypotheses
    clean, peaks = demodulate(frame)
    images, motions = hypotheses(clean,damp=True,motion_sigma=1. if peaks else 0.)
    return clean,images,peaks,motions