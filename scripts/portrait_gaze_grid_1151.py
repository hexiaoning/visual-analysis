"""Factorized neural eye proposals and independent mouth choices for a single thumbnail."""
import cv2
import numpy as np
from portrait_iris_fit_1101 import eye, fit, band
from portrait_preimage import BlockMeanCamera

# aperture, gaze x, gaze y, centre offset y
MODES = ((17,0,9,3), (5,0,7,5), (19,-11,0,0), (19,11,0,0))


def guide(base, anchors, mode):
    h,gx,gy,offset = mode
    gray = cv2.cvtColor(base,cv2.COLOR_BGR2GRAY).astype('f')
    texture = band(gray)
    y,x = np.indices((64,96),dtype='f')
    result = base.astype('f')
    for _,cx,cy,tilt,gain in anchors:
        region = np.s_[cy-32:cy+32,cx-48:cx+48]
        model,iris = eye(h,gx,gy,tilt)
        glint = np.exp(-((x-44-gx)**2+(y-28-gy)**2)/3.)
        target = np.roll(band(model+iris*glint*95),offset,0)
        mask = np.clip(3*(1-((x-48)/45)**2-((y-32)/26)**2),0,1)
        delta = np.clip(np.clip(gain,.75,1.25)*target-texture[region],-110,110)
        result[region] += (mask*delta)[...,None]
    return np.uint8(np.clip(result.round(),0,255))


def merge(base, other, upper):
    y,x = np.indices((512,512),dtype='f')
    if upper:
        r = ((x-256)/148)**4+((y-236)/54)**4
    else:
        r = ((x-256)/111)**4+((y-372)/51)**4
    mask = np.clip((1-r)*1.6,0,1)[...,None]
    return np.uint8(np.rint(base+mask*(other.astype('f')-base)).clip(0,255))


def generate(obs, seeds, decode):
    if (obs.shape!=(32,32,3) or obs.dtype!=np.uint8 or
            seeds.shape!=(3,512,512,3) or seeds.dtype!=np.uint8):
        raise ValueError('expected 32px BGR8 and three aligned single-image priors')
    cam = BlockMeanCamera(16)
    base = cam.project_smooth(obs,seeds[0])
    found = fit(cv2.cvtColor(base,cv2.COLOR_BGR2GRAY))
    if not found:
        raise ValueError('no binocular anchor')
    anchors = found[0][2]
    tops = [base]
    for mode in MODES:
        proposal = decode(guide(base,anchors,mode))
        tops.append(cam.project_smooth(obs,merge(base,proposal,True)))
    bottoms = [base]+[cam.project_smooth(obs,merge(base,x,False)) for x in seeds[1:]]
    # Only splice along a block boundary. Reuse the transition band from the base.
    bank = []
    for top in tops:
        for bottom in bottoms:
            pic = np.concatenate([top[:304],bottom[304:]])
            if not cam.contains(obs,pic):
                raise ArithmeticError('invalid replay')
            bank.append(pic)
    return np.stack(bank), anchors


def shortlist(obs, bank, clarity, similarity):
    """Filter before diversity selection. Similarity is measured against the input-derived prior."""
    from portrait_patch_posterior_1142 import patches, disagreement
    n = len(bank)
    if (np.shape(clarity)!=(n,) or np.shape(similarity)!=(n,)
            or not np.isfinite([clarity,similarity]).all()):
        raise ValueError('invalid scores')
    cam = BlockMeanCamera(16)
    if not all(cam.contains(obs,x) for x in bank):
        raise ValueError('replay mismatch')
    keep = [i for i in range(n) if clarity[i]>0 and similarity[i]>=.78]
    codes = {i:patches(bank[i]) for i in keep}
    selected = []
    for i in sorted(keep,key=lambda j:(j!=0,-similarity[j],-clarity[j],j)):
        if all(disagreement(codes[i],codes[j])>.30 for j in selected):
            selected.append(i)
    return selected


def representatives(obs, bank, clarity, similarity):
    """Find a separated set minimizing squared distance to all viable alternatives."""
    from itertools import product
    from portrait_patch_posterior_1142 import patches, disagreement
    if len(bank)!=15:
        raise ValueError("expected a 5 by 3 grid")
    original = shortlist(obs,bank,clarity,similarity)
    if not original:
        return []
    valid = [i for i in range(15) if clarity[i]>0 and similarity[i]>=.78]
    codes = {i:patches(bank[i]) for i in valid}
    dist = np.zeros((15,15))
    for i in valid:
        for j in valid:
            if j<i:
                dist[i,j] = dist[j,i] = disagreement(codes[i],codes[j])
    # Each row shares both eyes, hence cannot contain two separated candidates.
    groups = [[None]+[i for i in valid if i//3==k] for k in range(5)]
    def score(ids):
        cost = dist[np.ix_(valid,ids)].min(1)
        return (np.mean(cost**2),-sum(similarity[j] for j in ids),ids)
    best = score(original)
    for combo in product(*groups):
        ids = [j for j in combo if j is not None]
        if not ids or (0 in valid and 0 not in ids):
            continue
        if all(dist[i,j]>.30 for i in ids for j in ids if j<i):
            best = min(best,score(ids))
    return best[-1]