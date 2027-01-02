"""Exact-replay research camera for saturated eye regions on aligned portraits."""
import cv2
import numpy as np

from portrait_preimage import BlockMeanCamera

AREA = np.s_[164:300, 104:408]
CAM = BlockMeanCamera(2)


def glare():
    v, u = np.indices((256, 256))
    dx = np.minimum(abs(u*2+.5-190), abs(u*2+.5-322))
    return (dx/52.)**2+((v*2+.5-240)/25.)**2 <= 1.


def forward(pic):
    if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
        raise ValueError('expected 512px BGR8')
    obs = CAM.forward(pic)
    obs[glare()] = 255
    return obs


def support():
    return np.repeat(np.repeat(glare(), 2, 0), 2, 1)[AREA]


def composite(base, donor):
    """Extend boundary color differences into the clipped region by diffusion."""
    if donor.shape != (136, 304, 3) or donor.dtype != np.uint8:
        raise ValueError('invalid eye strip')
    mask = support()
    ref = base[AREA].astype('f')
    x = donor.astype('f')
    delta = ref-x
    # Correct the broad field from valid pixels only.
    weight = (~mask).astype('f')
    def blur(a, s):
        return cv2.GaussianBlur(a, (0, 0), s)
    for sigma in (14., 7., 3., 1.5):
        field = blur(delta*weight[..., None], sigma)/np.maximum(blur(weight, sigma), .001)[..., None]
        delta[mask] = field[mask]
        weight.fill(1.)
    alpha = np.clip(cv2.distanceTransform(mask.astype('u1'), cv2.DIST_L2, 5)/6., 0., 1.)
    z = base.copy()
    z[AREA] = np.rint(ref+(x+delta-ref)*alpha[..., None]).clip(0, 255).astype('u1')
    return z


def recover_visible(obs):
    if obs.shape != (256, 256, 3) or obs.dtype != np.uint8 or not np.all(obs[glare()] == 255):
        raise ValueError('expected saturated 256px observation')
    filled = cv2.inpaint(obs, glare().astype('u1'), 4., cv2.INPAINT_NS)
    base = cv2.resize(filled, (512, 512), interpolation=cv2.INTER_CUBIC)
    return CAM.project_smooth(filled, base)


def order(base, bank, budget):
    """Cover conditional eye shapes with a weighted greedy facility-location objective."""
    if bank.ndim != 4 or bank.shape[1:] != (136, 304, 3) or bank.dtype != np.uint8:
        raise ValueError('expected aligned eye strips')
    if not 1 <= budget <= len(bank):
        raise ValueError('invalid budget')
    mask = support()
    ring = cv2.dilate(mask.astype('u1'), np.ones((33, 33), 'u1')).astype(bool) & ~mask
    def code(x):
        g = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype('f')
        centered = g-np.mean(g[ring])
        scaled = centered/max(15., np.std(g[ring]))
        outside = cv2.resize(scaled*ring, (76, 34), interpolation=cv2.INTER_AREA)
        inside = cv2.resize((scaled-cv2.GaussianBlur(scaled, (0, 0), 5.))*mask,
                            (76, 34), interpolation=cv2.INTER_AREA)
        return outside.ravel(), inside.ravel()
    measured = code(base[AREA])[0]
    outer, inner = map(np.stack, zip(*(code(x) for x in bank)))
    loss = np.mean((outer-measured)**2, axis=1)
    eligible = np.argsort(loss)[:max(budget, min(96, len(bank)))]
    w = np.exp(-(loss[eligible]-loss.min())/max(.001, np.median(loss[eligible])*.35))
    y = inner[eligible]
    y /= np.maximum(1., np.linalg.norm(y, axis=1, keepdims=True))
    similarity = np.exp((np.clip(y@y.T, -1., 1.)-1.)*3.)
    covered = np.zeros(len(w))
    chosen = []
    for _ in range(budget):
        gain = np.maximum(similarity-covered, 0.)@w
        gain[chosen] = -1.
        j = int(gain.argmax())
        chosen.append(j)
        covered = np.maximum(covered, similarity[j])
    return eligible[chosen], eligible[:budget]


def propose(obs, bank, budget=8):
    base = recover_visible(obs)
    ids, _ = order(base, bank, budget)
    pool = np.stack([composite(base, bank[j]) for j in ids])
    if not all(np.array_equal(forward(z), obs) for z in pool):
        raise RuntimeError('replay failed')
    return pool, ids


def residuals(bank):
    """Factor the linear color continuation into a reusable donor term."""
    mask = support()
    alpha = np.clip(cv2.distanceTransform(mask.astype('u1'), cv2.DIST_L2, 5)/6., 0., 1.)
    known = (~mask).astype('f')
    norm = np.maximum(cv2.GaussianBlur(known, (0, 0), 14.), .001)
    def one(strip):
        pic = strip.astype('f')
        field = cv2.GaussianBlur(pic*known[..., None], (0, 0), 14.)/norm[..., None]
        delta = pic.copy()
        delta[mask] = field[mask]
        for sigma in (7., 3., 1.5):
            delta[mask] = cv2.GaussianBlur(delta, (0, 0), sigma)[mask]
        return ((pic-delta)*alpha[..., None])[mask]
    return np.stack([one(strip) for strip in bank])


def render(base, field, ids):
    """Stream candidate images using only residual pixels in the clipped blocks."""
    mask = support()
    start = base[AREA][mask].astype('f')-residuals(base[AREA][None])[0]
    for j in ids:
        if not 0 <= j < len(field):
            raise ValueError('invalid hypothesis')
        q = base.copy()
        q[AREA][mask] = np.rint(start+field[j]).clip(0, 255).astype('u1')
        yield q


def context(strip):
    """Only summarize visible skin, eyebrow and eyelid borders."""
    g = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY).astype('f')
    known = (~support()).astype('f')
    mean = (g*known).sum()/known.sum()
    feature = cv2.resize((g-mean)*known, (38, 17), interpolation=cv2.INTER_AREA).ravel()
    return feature/max(100., np.linalg.norm(feature))


def train(bank):
    """Learn conditional means and leave-one-out innovations on a separate eye bank."""
    x = np.stack([context(z) for z in bank])
    gram = x@x.T
    centered = np.eye(len(x))-np.ones_like(gram)/len(x)
    inverse = np.linalg.inv(centered@gram@centered+.25*np.eye(len(x)))
    operator = centered@inverse@centered
    weights = np.ones_like(gram)/len(x)+(gram-gram.mean(0))@operator
    # Multi-output kernel ridge; the intercept is unpenalized.
    field = residuals(bank)
    y = field.reshape(len(x), -1)
    innovations = (y-weights@y)/np.maximum(.1, 1.-weights.diagonal())[:, None]
    return x, operator, field, innovations.astype('f').reshape(field.shape)


def conditioned(base, model, ids, strength):
    x, operator, field, innovations = model
    if not np.isfinite(strength) or not 0. <= strength <= 1.:
        raise ValueError('invalid strength')
    w = 1./len(x)+((context(base[AREA])-x.mean(0))@x.T)@operator
    center = np.tensordot(w.astype('f'), field, axes=1)
    updated = center+strength*innovations[ids]
    return np.stack(list(render(base, updated, range(len(ids)))))


def dark_support(obs):
    """Look for bilateral, very dark layers that end above much brighter cheeks."""
    if obs.shape != (256, 256, 3) or obs.dtype != np.uint8 or not np.all(obs[glare()] == 255):
        raise ValueError('missing saturated eye regions')
    y = cv2.cvtColor(obs, cv2.COLOR_BGR2GRAY)
    for c in (95, 161):
        under = y[134:141, c-14:c+14]
        cheek = y[154:166, c-14:c+14]
        if np.quantile(under, .7) >= min(55., .4*np.median(cheek)):
            return False
    return True


def continue_layer(obs):
    """Continue a dark layer, declining to draw eyes through it."""
    if not dark_support(obs):
        raise ValueError('no bilateral support')
    filled = obs.copy()
    mask = glare()
    for c in (95, 161):
        color = np.median(obs[134:141, c-14:c+14], (0, 1))
        for u in range(c-26, c+26):
            rows = np.flatnonzero(mask[:, u])
            if not len(rows):
                continue
            top, bottom = rows[0]-1, rows[-1]+1
            lo, hi = obs[bottom, u].astype('f'), obs[top, u].astype('f')
            if lo.mean() < 65.:
                lo = .55*color+.45*lo
            t = np.clip((rows-top)/max(2., .26*(bottom-top)), 0., 1.)
            filled[rows, u] = np.rint(hi+(lo-hi)*t[:, None]).astype('u1')
    # Diffuse the seams inside the saturated region only.
    work = filled.astype('f')
    for _ in range(12):
        work[mask] = cv2.GaussianBlur(work, (5, 5), .9)[mask]
    filled = np.rint(work).astype('u1')
    return CAM.project_smooth(filled, cv2.resize(filled, (512, 512), interpolation=cv2.INTER_CUBIC))


def generate(obs, bank, budget=8):
    if dark_support(obs):
        return continue_layer(obs)[None], 'opaque'
    return propose(obs, bank, budget)[0], 'hypotheses'