"""Cover a finite product of eye and mouth hypotheses with a fixed anchor."""
from itertools import product
import numpy as np
from portrait_expression_pairs_1169 import independent, render
from portrait_pair_cover_1160 import regional_losses
from portrait_patch_posterior_1142 import patches
from portrait_feature_fidelity_1051 import camera_for

REGIONS = (np.s_[160:304,112:256], np.s_[160:304,256:400],
           np.s_[304:448,144:368])


def sources(obs, anchor):
    return np.stack([anchor]+[render(obs,anchor,independent([j*np.pi/4]*3))
                               for j in range(8)])


def compose(obs, pool, address):
    if (len(address)!=3 or any(not isinstance(j,(int,np.integer)) or
                              j<0 or j>=len(pool) for j in address)):
        raise ValueError('invalid region address')
    pic = pool[0].copy()
    for box,j in zip(REGIONS,address):
        pic[box] = pool[j][box]
    if not camera_for(obs).contains(obs,pic):
        raise ValueError('inconsistent replay')
    return pic


def grid(pool):
    codes = [patches(x) for x in pool]
    dist = np.stack([regional_losses(codes,x) for x in pool])
    rows = np.array(list(product(range(len(pool)),repeat=3)))
    d = dist[rows[:,None,:],rows[None,:,:],np.arange(3)]
    return rows, np.median(d,axis=2), d.max(axis=2)


def panel(median, worst, limit=6, preferred=None):
    """Require separated outputs. Reward coverage in all regions of each proposal."""
    if (median.shape!=worst.shape or median.ndim!=2 or not len(median)
            or median.shape[0]!=median.shape[1] or not 1<=limit<=len(median)
            or not np.isfinite([median,worst]).all() or (median>worst).any()):
        raise ValueError('invalid pairwise losses or limit')
    if preferred is None:
        preferred = np.ones(len(median),bool)
    if preferred.shape!=(len(median),) or preferred.dtype!=bool:
        raise ValueError('invalid priority mask')
    selected = [0]
    best = worst[0].copy()
    valid = median[0]>.30
    while len(selected)<limit and valid.any():
        ids = np.flatnonzero(valid & preferred if (valid & preferred).any() else valid)
        # Prioritize newly covered addresses. Break ties by overall residual.
        after = np.minimum(best,worst[ids])
        scores = (after>.30).sum(1)+after.mean(1)
        j = int(ids[scores.argmin()])
        selected.append(j)
        best = np.minimum(best,worst[j])
        valid &= median[j]>.30
    return selected

def balanced(rows, median, worst, limit=6):
    """Prefer coherent expression changes before mixed-direction alternatives."""
    if (rows.ndim!=2 or rows.shape[1]!=3 or len(rows)!=len(median)
            or not np.array_equal(rows[0],np.zeros(3))):
        raise ValueError('invalid address table')
    same = (rows[:,0]==rows[:,1]) & (rows[:,1]==rows[:,2])
    return panel(median,worst,limit,preferred=same)