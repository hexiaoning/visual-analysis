"""Single-thumbnail regional fitting and independent reranking at two resolutions."""
import cv2
import numpy as np
from portrait_contour_library_1159 import addresses, compose
from portrait_feature_fidelity_1051 import camera_for
from portrait_shape_fit_1163 import proposals


def generate(obs, prior, library, count=8):
    cam = camera_for(obs)
    base = cam.project_smooth(obs,prior)
    # Keep coarse retrieval comparable, then use every measured cell for refinement.
    tiny = cv2.resize(obs,(32,32),interpolation=cv2.INTER_AREA)
    rows = addresses(library,[tiny],count)[0]
    originals, losses = [], []
    for triple in zip(*rows):
        (pic,), info = proposals(obs,base,library,triple,(.57,))
        originals.append(pic)
        losses.append([r[1] for r in info])
    order = np.argsort(losses,axis=0,kind='stable')
    fitted = [compose(obs,base,[originals[j] for j in row]) for row in order]
    return np.stack([base,*originals,*fitted]),order


def representative(bank, quality, similarity):
    """Pick a central sharp proposal before removing lookalikes."""
    from portrait_patch_posterior_1142 import disagreement, patches
    if len(quality)!=len(bank) or len(similarity)!=len(bank) or not np.isfinite([quality,similarity]).all():
        raise ValueError('invalid scores')
    valid = [j for j in range(len(bank)) if quality[j]>0 and similarity[j]>=.78]
    if not valid:
        return None
    codes = [patches(bank[j]) for j in valid]
    distance = np.zeros(len(valid))
    for i,x in enumerate(codes):
        for j in range(i):
            d = disagreement(x,codes[j])
            distance[i] += d
            distance[j] += d
    return valid[int(np.argmin(distance))]