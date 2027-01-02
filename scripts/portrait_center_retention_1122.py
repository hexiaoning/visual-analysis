"""Keep a qualified central face when searching for distinct alternatives."""
from itertools import combinations

import cv2
import numpy as np

from portrait_phase_regression_1121 import alternatives
from portrait_strip_camera_1119 import project


def spacing_field():
    """A smooth horizontal inverse map with opposite upper and lower displacements."""
    y,x = np.indices((512,512),dtype='f')
    eye = np.exp(-.5*(((y-235.)/39.)**4+((x-256.)/110.)**4))
    mouth = np.exp(-.5*(((y-364.)/43.)**4+((x-256.)/84.)**4))
    field = 7.5*np.tanh((x-256.)/29.)*(eye-mouth)
    return x,y,field


def extend(obs, calibrated):
    """Original six hypotheses, then opposing spacing changes for each center."""
    views = list(alternatives(obs,calibrated))
    x,y,field = spacing_field()
    for center in views[:2]:
        for sign in (-1.,1.):
            q = cv2.remap(center,x+sign*field,y,cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REFLECT101)
            views.append(project(obs,q))
    return np.stack(views)


def retain(scores, coherence, minimum, links):
    """Choose a qualified center before maximizing pairwise distinct coverage.

    Prefer the first calibrated center when available. At most one proposal
    per signed deformation, and at most two additional proposals. All edges
    must pass the existing pair checks, including those incident to the center.
    """
    n = len(scores)
    if n not in (6,10) or len(coherence) != n:
        raise ValueError('expected six or ten candidates')
    if not np.isfinite(minimum) or not 0 <= minimum <= 1 or not np.isfinite(coherence).all():
        raise ValueError('invalid quality calibration')
    if any(s is not None and not np.isfinite(s) for s in scores):
        raise ValueError('invalid evidence')
    edges = set()
    for a,b in links:
        if not 0 <= a < b < n:
            raise ValueError('invalid pair')
        edges.add((a,b))
    valid = [i for i,s in enumerate(scores) if s is not None and coherence[i]>=minimum]
    if not valid:
        return []
    anchor = next((i for i in (0,1) if i in valid),None)
    seeds = [anchor] if anchor is not None else []
    rest = [i for i in valid if i>=2]
    # Corresponding deformations of different generators count as one mode.
    modes = [0,0,1,2,1,2,3,4,3,4]
    best = seeds
    def rank(group):
        return len(group),sum(scores[j] for j in group)
    for size in (1,2):
        for extra in combinations(rest,size):
            group = seeds+list(extra)
            if len({modes[j] for j in group}) != len(group):
                continue
            if all(p in edges for p in combinations(group,2)) and rank(group)>rank(best):
                best = group
    return best

def contrast_pair(scores, coherence, minimum, links, primary):
    """An alternate two-way comparison, never append it to the primary gallery.

    Only offer opposing changes along the same axis. Neither side may have
    been shown in the primary view, even through the other generator.
    """
    links = list(links)
    if list(primary) != retain(scores, coherence, minimum, links):
        raise ValueError('unexpected primary set')
    if not primary or primary[0] >= 2:
        return []
    used = {(i-2)//4 for i in primary if i>=2}
    options = []
    for i,j in links:
        if i < 2 or (i-2)//4 != (j-2)//4 or (i-2)//4 in used or i%2 == j%2:
            continue
        if any(scores[k] is None or coherence[k] < minimum for k in (i,j)):
            continue
        options.append((i,j))
    if not options:
        return []
    def rank(pair):
        a,b = pair
        return (min(scores[a],scores[b]),scores[a]+scores[b],-a,-b)
    return list(max(options,key=rank))


def suppress_peaks(obs, pic):
    """Suppress isolated strong spectral lines, then restore all sensor means."""
    from portrait_display_probes_1115 import periodicity
    from portrait_strip_camera_1119 import observe
    if not np.array_equal(observe(pic),obs):
        raise ValueError('mismatched camera input')
    win = np.outer(np.hanning(64),np.hanning(64))
    f = np.fft.fftfreq(64)
    high = np.hypot(f[:,None],f)>.18
    best = pic
    score = periodicity(pic)
    for _ in range(4):
        if score <= .05:
            break
        y = cv2.cvtColor(best,cv2.COLOR_BGR2GRAY).astype('f')
        delta = np.zeros_like(y)
        for v in range(192,321,32):
            for u in range(128,321,32):
                tile = y[v:v+64,u:u+64]
                spectrum = np.fft.fft2((tile-tile.mean())*win)
                power = np.abs(spectrum)**2
                mass = power[high].sum()+1.e6
                if power[high].max() <= .045*mass:
                    continue
                gain = np.maximum(0.,1.-np.sqrt(.014*mass/(power+1.e-8)))
                correction = np.fft.ifft2(spectrum*gain*high).real
                delta[v:v+64,u:u+64] += (1.6*win)*correction
        if not delta.any():
            break
        proposal = project(obs,best-delta[...,None])
        current = periodicity(proposal)
        if current >= score and score > .14:
            # A spatially coherent grid can survive local attenuation. Only
            # subtract frequencies present with consistent phase across tiles.
            tiles = y.reshape(8,64,8,64).transpose(0,2,1,3)
            spectra = np.fft.fft2(tiles)
            mean = spectra.mean(axis=(0,1))
            strength = np.mean(np.abs(spectra)**2,axis=(0,1))
            locked = high & (np.abs(mean)**2 > .9*strength) & (np.abs(mean)>4096)
            if locked.any():
                wave = np.tile(np.fft.ifft2(mean*locked).real,(8,8))
                proposal = project(obs,best-wave[...,None])
                current = periodicity(proposal)
        if current >= score:
            break
        best,score = proposal,current
    return best