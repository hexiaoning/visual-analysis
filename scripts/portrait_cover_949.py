"""Blind selection and rendering of representatives for a quantized portrait input."""
import cv2
import numpy as np

from portrait_shared_observation_942 import project


def plan(grad, face, distortion, budget, neighbors=12):
    """Greedy facility location with self-matches suppressed and a soft joint gate."""
    n = len(distortion)
    if (grad.shape != (n, n) or face.shape != (n, n) or distortion.shape != (n,)
            or not all(np.isfinite(x).all() for x in (grad, face, distortion))
            or distortion.min(initial=0.) < 0 or type(budget) is not int
            or type(neighbors) is not int or not 1 <= budget <= n or not 1 <= neighbors < n):
        raise ValueError("Invalid dictionary statistics or budget")

    def soft(score):
        return 1./(1.+np.exp(-np.clip(score, -30., 30.)))

    similarity = soft((grad-.55)/.08)*soft((face-.40)/.09)
    np.fill_diagonal(similarity, 0.)
    plausibility = 1./(1.+(distortion/18.)**2)
    affinity = similarity*plausibility[:, None]
    # Sum of per-training-example improvements in coverage, not pairwise spread.
    selected = []
    remaining = affinity.copy()
    used = np.zeros(n, bool)
    for _ in range(budget):
        gains = remaining@plausibility
        gains[used] = -np.inf
        j = int(gains.argmax())
        used[j] = True
        remaining -= remaining[j].copy()
        np.maximum(remaining, 0., out=remaining)
        scores = affinity[:, j].copy()
        scores[j] = -np.inf
        group = np.argsort(-scores, kind="stable")[:neighbors]
        selected.append([j, *group.tolist()])
    return np.asarray(selected, dtype=np.int32)


def _blur(a, sigma):
    return cv2.GaussianBlur(a, (0, 0), sigma)


def _rms(x):
    return np.sqrt(cv2.boxFilter(x*x, -1, (39, 39))+1.)


def render(code, levels, bank, group):
    """Return the representative and two contrast-matched consensus variants."""
    if (bank.ndim != 3 or bank.shape[1:] != (512, 512) or bank.dtype != np.uint8
            or group.ndim != 1 or len(group) < 2 or group.dtype.kind not in "iu"
            or group.min() < 0 or group.max() >= len(bank) or len(set(group)) != len(group)):
        raise ValueError("Invalid source group")
    q = project(code, levels, bank[group[0]])
    a = q.astype('f')
    mean = np.mean(bank[group[1:]], axis=0, dtype=np.float32)
    # Preserve illumination, normalize mid-frequency contrast, and re-use fine
    # texture only where the consensus and anchor have similar local gradients.
    low = _blur(a, 14.)
    mid = a-low
    detail = mean-_blur(mean, 14.)
    scale = np.clip(_rms(mid)/_rms(detail), .5, 3.)
    agreement = cv2.boxFilter(mid*detail, -1, (39, 39))/(_rms(mid)*_rms(detail))
    fine = a-_blur(a, 1.8)
    ensemble = scale*detail+np.clip(agreement, 0., 1.)*.65*fine
    out = [q]
    for amount in (.55, .9):
        band = (1.-amount)*mid+amount*ensemble
        image = low+band*np.clip(_rms(mid)/_rms(band), .7, 1.6)
        out.append(project(code, levels, np.rint(image).clip(0, 255).astype(np.uint8)))
    return np.stack(out)


def shortlist(gradient, face, groups, distortion, budget):
    """Select rendered candidates by coverage on non-contributing training faces."""
    n, m = gradient.shape
    if (face.shape != (n, m) or groups.ndim != 2 or groups.shape[0] != n
            or groups.dtype.kind not in 'iu' or groups.size == 0
            or groups.min() < 0 or groups.max() >= m or distortion.shape != (m,)
            or type(budget) is not int or not 1 <= budget <= n
            or not all(np.isfinite(q).all() for q in (gradient, face, distortion))
            or np.any(distortion < 0)):
        raise ValueError("Invalid coverage matrices")
    # Smooth approximation of the intersection, excluding the anchor and
    # every neighbor involved in rendering this particular output.
    a = (gradient-.55)/.055
    b = (face-.40)/.065
    scores = 1./(1.+np.exp(-np.clip(a, -30., 30.)))/(1.+np.exp(-np.clip(b, -30., 30.)))
    scores[np.arange(n)[:, None], groups] = 0.
    weight = 1./(1.+(distortion/18.)**2)
    selected = []
    for _ in range(budget):
        gains = scores@weight
        gains[selected] = -np.inf
        k = int(gains.argmax())
        selected.append(k)
        scores -= scores[k].copy()
        np.maximum(scores, 0., out=scores)
    return selected
