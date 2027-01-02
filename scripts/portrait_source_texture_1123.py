"""Second-pass controlled variants for natural motion exposures."""
import cv2
import numpy as np

from portrait_complement_1117 import select
from portrait_display_probes_1115 import assess, byte, gray, periodicity, smooth


def ungrid(pic):
    """Suppress narrow local peaks only when their measured concentration drops."""
    y = gray(pic)
    win = np.outer(np.hanning(64),np.hanning(64))
    f = np.fft.fftfreq(64)
    high = np.hypot(f[:,None],f) > .18
    best = pic
    score = periodicity(best)
    for _ in range(4):
        if score <= .05:
            break
        delta = np.zeros_like(y)
        for v in range(192,321,32):
            for u in range(128,321,32):
                block = y[v:v+64,u:u+64]
                z = np.fft.fft2(win*(block-block.mean()))
                power = np.abs(z)**2
                mass = power[high].sum()+1.e6
                if power[high].max() <= .045*mass:
                    continue
                gain = np.maximum(0.,1.-np.sqrt(.009*mass/(power+1.e-8)))
                delta[v:v+64,u:u+64] += 1.55*win*np.fft.ifft2(z*gain*high).real
        trial = byte(best.astype('f')-delta[...,None])
        value = periodicity(trial)
        if value >= score:
            break
        best,score,y = trial,value,gray(trial)
    return best


def source_bank(raw, support, bank):
    if (raw.shape != (512,512,3) or bank.shape != (12,*raw.shape) or
            support.shape != raw.shape[:2] or not np.isfinite(support).all()
            or raw.dtype != np.uint8 or bank.dtype != np.uint8):
        raise ValueError('expected one image, its support and twelve renderings')
    weight = cv2.erode((support>=.999).astype('f'),np.ones((9,9),'uint8'))
    y = gray(raw)
    anchors = []
    for k in (2,3):
        src = .6*gray(bank[k])+.4*y
        donor = gray(bank[k-2])
        high = donor-smooth(donor,1.35)
        energy = np.sqrt(cv2.blur(high**2,(19,19))+.25)
        target = np.sqrt(cv2.blur((src-smooth(src,2.))**2,(19,19))+.5)
        # Bound changes in areas with little evidence for a strong transition.
        corr = high*np.minimum(1.,target/energy)
        for amplitude in (.3,.6,1.):
            shift = src-y+amplitude*corr
            trial = byte(raw.astype('f')+(weight*shift)[...,None])
            anchors.append(ungrid(trial))
    return np.stack(anchors)


def evaluate(raw, support, bank, cal, detect, vectors):
    z = source_bank(raw,support,bank)
    m = assess(raw,raw,z,cal,detect,vectors)
    m['ids'] = select(m)
    return z,m


def conservative(report, support):
    """Require a supported face and prefer the smallest eligible texture dose."""
    from portrait_pose_control_1012 import WINDOWS
    if (support.shape != (512,512) or not np.isfinite(support).all()
            or len(report['rows']) != 6):
        raise ValueError('expected six source proposals and a finite support map')
    if any(np.mean(support[y:y+88,x:x+w] >= .999) < .5 for x,y,w in WINDOWS):
        return []
    for dose in range(3):
        group = [dose,dose+3]
        subset = dict(rows=[report['rows'][i] for i in group],links=[])
        valid = select(subset)
        if valid:
            return [group[valid[0]]]
    return []