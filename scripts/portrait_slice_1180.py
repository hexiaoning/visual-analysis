"""Infer long inter-frame shifts from repeated edges in a single exposure."""
import cv2
import numpy as np


def lags(gray):
    """Rank two disjoint seven-tap spacings from a windowed, whitened spectrum."""
    if gray.shape != (256, 256) or not np.isfinite(gray).all():
        raise ValueError("expected a finite 256x256 window")
    band = gray.astype('f')
    band -= cv2.GaussianBlur(band, (0,0), 3)
    band /= np.sqrt(cv2.GaussianBlur(band**2, (0,0), 7)+2)
    taper = np.hanning(256)
    power = abs(np.fft.fft2(band*np.outer(taper,taper)))**2
    fy,fx = np.fft.fftfreq(256)[:,None],np.fft.fftfreq(256)[None,:]
    cep = np.fft.ifft2(np.log1p(power)*np.exp(-(np.hypot(fy,fx)/.23)**4)).real
    cep = np.fft.fftshift(cep).astype('f')
    cep -= cv2.GaussianBlur(cep,(0,0),3)
    y,x = np.mgrid[-20:20.25:.25,0:20.25:.25].astype('f')
    length = np.hypot(x,y)
    score = np.zeros_like(x)
    for k in range(1,5):
        score += cv2.remap(cep,128+k*x,128+k*y,cv2.INTER_LINEAR)/k
    score[(length<6)|(length>20)] = -np.inf
    result = []
    for _ in range(2):
        pos = np.unravel_index(score.argmax(),score.shape)
        u,v = float(x[pos]),float(y[pos])
        result.append((u,v))
        score[np.minimum(np.hypot(x-u,y-v),np.hypot(x+u,y+v))<.28*length] = -np.inf
    return result


def recover(raw):
    """Compare global and spatially varying spacing. Return diagnostic hypotheses."""
    if raw.shape != (512,512,3) or raw.dtype != np.uint8:
        raise ValueError("expected aligned BGR8")
    y = cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY).astype('f')
    global_lags = lags(y[160:416,128:384])
    out = np.zeros((4,512,512),'f')
    taper = np.outer(np.hanning(256),np.hanning(256)).astype('f')
    weights = np.zeros_like(y)
    fy,fx = np.fft.fftfreq(256)[:,None],np.fft.rfftfreq(256)[None,:]
    penalty = .012+.07*(np.hypot(fx,fy)/.21)**4
    for top in (0,96,192,256):
        for left in (0,128,256):
            box = np.s_[top:top+256,left:left+256]
            g = y[box]
            signal = np.fft.rfft2((g-cv2.GaussianBlur(g,(0,0),14))*taper)
            weights[box] += taper**2
            for j,(u,v) in enumerate(global_lags+lags(g)):
                phase = 2*np.pi*(fx*u+fy*v)
                response = (1+2*sum(np.cos(k*phase) for k in (1,2,3)))/7
                gain = response*(1+penalty)/(response**2+penalty)
                out[j][box] += taper*np.fft.irfft2(signal*(gain-1))
    delta = out/np.maximum(.16,weights)
    return np.clip(np.rint(raw[None]+delta[...,None]),0,255).astype('uint8'),global_lags