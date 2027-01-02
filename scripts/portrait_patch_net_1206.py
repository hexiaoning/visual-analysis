"""Learn a local luminance prior for selecting and merging exact portrait preimages."""
import cv2
import numpy as np
from portrait_context_ridge_1173 import features
from portrait_feature_fidelity_1051 import camera_for


def forward(x, weights):
    a, b, c, d, e, f = weights
    u = np.maximum(0, x @ a + b)
    v = np.maximum(0, u @ c + d)
    return u, v, v @ e + f


def train(x, y, epochs=18):
    if (x.shape != (len(x), 25) or y.shape != (len(x), 64) or not len(x)
            or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError('invalid training pairs')
    rng = np.random.default_rng(1206)
    weights = []
    for n, m in [(25, 96), (96, 96), (96, 64)]:
        gain = (.12 if m == 64 else 2.) / n
        weights.extend([rng.normal(0, np.sqrt(gain), (n, m)).astype('f'), np.zeros(m, 'f')])
    first = [np.zeros_like(w) for w in weights]
    second = [np.zeros_like(w) for w in weights]
    t = 0
    for epoch in range(epochs):
        order = rng.permutation(len(x))
        lr = .002 if epoch < epochs * .75 else .00045
        for j in range(0, len(x), 512):
            ids = order[j:j+512]
            a = x[ids]
            u, v, pred = forward(a, weights)
            dz = np.clip(pred - y[ids], -.8, .8) / len(ids)
            dv = (dz @ weights[4].T) * (v > 0)
            du = (dv @ weights[2].T) * (u > 0)
            grads = [a.T @ du, du.sum(0), u.T @ dv, dv.sum(0), v.T @ dz, dz.sum(0)]
            t += 1
            for g, w, m, s in zip(grads, weights, first, second):
                m *= .9
                m += .1*g
                s *= .999
                s += .001*g*g
                w -= lr * (m/(1-.9**t)) / (np.sqrt(s/(1-.999**t)) + 1.e-7)
    return weights


def estimate(obs, weights):
    if obs.shape != (64, 64, 3):
        raise ValueError('requires a 64px crop')
    x, rms = features(obs)
    delta = forward(x, weights)[2]*rms
    delta = delta.reshape(64, 64, 8, 8).transpose(0, 2, 1, 3).reshape(512, 512)
    return cv2.resize(cv2.cvtColor(obs.astype('f'), cv2.COLOR_BGR2GRAY),
                      (512, 512), interpolation=cv2.INTER_CUBIC) + delta


def fuse(obs, pool, weights):
    """Weight consistent signed edges locally and compensate for lost texture energy."""
    cam = camera_for(obs)
    if len(pool) < 2 or not all(cam.contains(obs, z) for z in pool):
        raise ValueError('need replayable proposals')
    prior = estimate(obs, weights)
    y = np.stack([cv2.cvtColor(x.astype('f'), cv2.COLOR_BGR2GRAY) for x in pool])

    def smooth(a, sigma):
        return np.stack([cv2.GaussianBlur(x, (0, 0), sigma) for x in a])

    diff = smooth(y-prior, 1.6)
    power = smooth(diff**2, 6.)
    cost = power / (6. + np.mean(power, axis=0))
    prob = np.exp(-2.5 * cost)
    prob /= prob.sum(0)
    low = smooth(y, 1.35)
    hi = y-low
    coarse = (prob*low).sum(0)
    texture = (prob*hi).sum(0)
    energy = smooth(np.stack([(prob*hi**2).sum(0), texture**2]), 6.)
    gain = np.minimum(2., np.sqrt((energy[0]+.25)/(energy[1]+.25)))
    mean = coarse + gain*texture
    corrected = mean + .42*cv2.GaussianBlur(prior-mean, (0, 0), 1.4)
    for value in (mean, corrected):
        draft = pool[0].astype('f') + (value-y[0])[..., None]
        yield cam.project_smooth(obs, np.clip(np.rint(draft), 0, 255).astype('u1'))


CENTERS = ((193, 233), (319, 233), (256, 370))


def crops(pic):
    gray = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY)
    return np.stack([gray[y-56:y+56, x-72:x+72] for x, y in CENTERS])


def branch(obs, base, library, count=3):
    """Match eye and mouth shapes separately before transferring their fine bands."""
    cam = camera_for(obs)
    if (not cam.contains(obs, base) or library.shape[1:] != (3, 112, 144)
            or library.dtype != np.uint8 or not 1 <= count <= len(library)):
        raise ValueError('invalid crop library or base')
    yy, xx = np.mgrid[-48:48, -64:64]
    alpha = np.exp(-.5*((yy/32)**6 + (xx/46)**6)).astype('f')
    drafts = [base.astype('f') for _ in range(count)]

    def band(z, lo, hi):
        return cv2.GaussianBlur(z, (0, 0), lo) - cv2.GaussianBlur(z, (0, 0), hi)

    for k, ((x, y), patch) in enumerate(zip(CENTERS, crops(base))):
        a = patch.astype('f')
        shape = band(a, 3., 10.)[8:-8, 8:-8]
        texture = band(a, .4, 4.)[8:-8, 8:-8]
        scores = []
        for j, donor in enumerate(library[:, k]):
            result = cv2.matchTemplate(band(donor.astype('f'), 3., 10.), shape,
                                       cv2.TM_CCORR_NORMED)
            _, score, _, (u, v) = cv2.minMaxLoc(result)
            scores.append((score, j, u, v))
        for draft, (_, j, u, v) in zip(drafts, sorted(scores, reverse=True)):
            tex = band(library[j, k].astype('f'), .4, 4.)[v:v+96, u:u+128]
            scale = np.clip(texture.std() / max(1., tex.std()), .65, 1.4)
            delta = alpha * (scale*tex - .83*texture)
            draft[y-48:y+48, x-64:x+64] += delta[..., None]
    for draft in drafts:
        yield cam.project_smooth(obs, np.clip(np.rint(draft), 0, 255).astype('u1'))


def shortlist(obs, proposals, clarity, vectors):
    """Initial screening only. Feature agreement does not rule out ghost edges."""
    from portrait_patch_posterior_1142 import patches, disagreement
    cam = camera_for(obs)
    if (len(proposals) != 11 or np.shape(clarity) != (11,) or vectors.ndim != 2
            or len(vectors) != 11 or not np.isfinite(clarity).all()
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1., atol=1.e-4)
            or not all(cam.contains(obs, z) for z in proposals)):
        raise ValueError('expected eleven replayable proposals with scores and unit vectors')
    codes = [patches(z) for z in proposals]
    ids = []
    for j in (7, 6, 0, 1, 2, 3, 4, 5, 8, 9, 10):
        if (clarity[j] > 0 and vectors[j] @ vectors[0] >= .78
                and all(disagreement(codes[j], codes[k]) > .30 for k in ids)):
            ids.append(j)
    return ids