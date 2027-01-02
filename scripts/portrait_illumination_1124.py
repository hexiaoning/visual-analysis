"""Offline illumination probes for underexposed face crops."""
import numpy as np
from portrait_display_probes_1115 import byte, gray, smooth


def lighting(raw):
    if raw.shape != (512,512,3) or raw.dtype != np.uint8:
        raise ValueError('expected one BGR8 face')
    y = gray(raw)
    region = np.s_[166:410,123:389]
    middle = np.median(y[region])
    # The dark tail may be black hair. Never infer illuminant from the darkest samples.
    pixels = raw[region][y[region]>=middle]
    chroma = np.median(pixels.astype('f'),axis=0)
    balance = np.clip((chroma.mean()+8.)/(chroma+8.),.64,1.6)
    neutral = raw.astype('f')*(.25+.75*balance)
    low = smooth(gray(neutral),16.)
    gain = np.clip((142./(low+10.))**.65, .8, 2.6)
    corrected = neutral*gain[...,None]
    shadow = 255.*(np.clip(corrected,0.,255.)/255.)**.68
    mono = gray(shadow)[...,None]
    return np.stack([byte(corrected),byte(shadow),byte(.8*mono+.2*shadow)])