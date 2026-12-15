"""Fit fine luminance structure against the observed block grid before synthesis."""
from itertools import product

import cv2
import numpy as np

import portrait_joint_heads as joint
from portrait_local_texture import REGIONS, _window


def _gray(pic):
    return np.float32(cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY))


def _fit(source, target, weight):
    # Refit illumination after each spatial step. A dark outline must not
    # become a bright one, even if that would reduce the pixel error.
    source = source-np.sum(source*weight, axis=(-2, -1), keepdims=True)
    power = np.sum(source*source*weight, axis=(-2, -1))
    cross = np.sum(source*(target*weight), axis=(-2, -1))
    slope = np.clip((cross+16.)/(power+16.), .52, 1.8)
    residual = target-source*slope[..., None, None]
    energy = np.sum(target*target*weight)
    cost = np.sum(residual*residual*weight, axis=(-2, -1))/(energy+16.)
    return cost+.025*np.log(slope)**2, slope, residual


def _mapping(params, x, y):
    a, b, c, d, e, f = params
    return x+a+c*x+d*y, y+b+e*x+f*y


def register(source, target, weight, pitch, initial):
    """Gauss-Newton updates through area averaging of the warped training patch."""
    h, w = target.shape
    height, width = h*pitch, w*pitch
    y, x = np.indices((height, width), dtype=np.float32)
    x -= (width-1)*.5
    y -= (height-1)*.5
    if source.shape != (height+64, width+64):
        raise ValueError("Registration needs a 32px margin")
    # Optimize on a 4px grid, refining at full resolution once accepted.
    sy, sx = y[1::4, 1::4]+.5, x[1::4, 1::4]+.5
    smoothed = cv2.GaussianBlur(source, (0, 0), 1.8)
    params = np.array([*initial, 0., 0., 0., 0.], np.float32)
    scale = np.float32([1., 1., 1./80, 1./80, 1./80, 1./80])

    def sample(pic, q, u, v):
        maps = _mapping(q, u, v)
        return cv2.remap(pic, maps[0]+(width-1)*.5+32., maps[1]+(height-1)*.5+32.,
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    def pool(pic):
        return cv2.resize(pic, (w, h), interpolation=cv2.INTER_AREA)

    def assess(q):
        pic = sample(source, q, x, y)
        loss, slope, _ = _fit(pool(pic), target, weight)
        return float(loss), float(slope), pic

    baseline = assess(params)
    best, best_q = np.inf, params
    for _ in range(6):
        z = sample(smoothed, params, sx, sy)
        cost, gain, residual = _fit(pool(z), target, weight)
        penalty = .15*np.sum(params[2:]**2)+.00008*np.sum(params[:2]**2)
        if cost+penalty < best:
            best, best_q = cost+penalty, params
        dx = cv2.Sobel(z, -1, 1, 0, scale=1./32.)
        dy = cv2.Sobel(z, -1, 0, 1, scale=1./32.)
        fields = [dx, dy, sx*dx, sy*dx, sx*dy, sy*dy]
        jac = np.stack([pool(f).ravel() for f in fields], 1)*scale*gain
        jac -= weight.reshape(1, -1)@jac
        normal = jac.T*weight.ravel()
        lhs = normal@jac+np.diag([.04, .04, .15, .15, .15, .15])
        rhs = normal@residual.ravel()-.04*params/scale
        step = np.clip(np.linalg.solve(lhs, rhs), -5., 5.)
        params = np.float32(params+.85*scale*step)
        params[:2] = np.clip(params[:2], -21., 21.)
        params[2:] = np.clip(params[2:], -.13, .13)
    revised = assess(best_q)
    if revised[0] >= baseline[0]:
        return baseline, baseline[0]
    return revised, baseline[0]


class Bank:
    def __init__(self, samples):
        if (samples.ndim != 3 or samples.dtype != np.uint8 or
                samples.shape[1:] != (320, 320) or len(samples) < 16):
            raise ValueError("Expected at least 16 local 320px greyscale samples")
        self.samples = samples
        self.small = np.stack([cv2.resize(p, (40, 40), interpolation=cv2.INTER_AREA) for p in samples])

    def modes(self, reference, region, count):
        pitch = 512//len(reference)
        if pitch not in (8, 16, 32) or reference.shape != (512//pitch,)*2:
            raise ValueError("Expected a 16, 32 or 64px luminance observation")
        top, bottom, left, right = region
        target = reference[top//pitch:bottom//pitch, left//pitch:right//pitch]
        h, w = target.shape
        mask = _window(region)
        weight = .14+cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA)
        weight /= weight.sum()
        target = target-(weight*target).sum()
        if (weight*target**2).sum() < 12.:
            return []
        n = len(self.samples)
        best = np.full(n, np.inf)
        offsets = np.zeros((n, 2), np.int32)
        y, x = top-128, left-96
        k = pitch//8
        for dx, dy in product(range(-2, 3), repeat=2):
            a, b = y//8+dy, x//8+dx
            patches = self.small[:, a:a+h*k, b:b+w*k]
            pooled = patches.reshape(n, h, k, w, k).mean((2, 4), dtype=np.float32)
            costs = _fit(pooled, target, weight)[0]+.002*(dx*dx+dy*dy)
            better = costs < best
            best[better], offsets[better] = costs[better], (8*dx, 8*dy)
        rows = []
        for j in np.argsort(best, kind='stable')[:16]:
            src = self.samples[j, y-32:y+pitch*h+32, x-32:x+pitch*w+32]
            (cost, gain, registered), before = register(np.float32(src), target, weight, pitch, offsets[j])
            if cost > .68:
                continue
            # Only the signed high-frequency band is used. Color, lighting,
            # and the face outside these masks come from the input's estimate.
            high = registered-cv2.GaussianBlur(registered, (0, 0), .50*pitch)
            vector = cv2.resize(high*mask, (36, 20), interpolation=cv2.INTER_AREA).ravel()
            rows.append((cost, int(j), before, gain*high, vector/(np.linalg.norm(vector)+1.e-5)))
        result = []
        for _ in range(min(count, len(rows))):
            def value(r):
                proximity = max((float(r[4]@q[4]) for q in result), default=0.)
                return r[0]+.14*proximity
            index = min(range(len(rows)), key=lambda i: value(rows[i]))
            result.append(rows.pop(index))
        return result


def _recipes(modes, count):
    # Avoid reconstructing several regions from the same training photograph.
    options = [range(len(rows)) if rows else [-1] for rows in modes]
    recipes = []
    for ids in product(*options):
        picked = [row[j][1] for row, j in zip(modes, ids) if j >= 0]
        if picked and len(set(picked)) == len(picked):
            recipes.append(ids)
    used = set()
    for _ in range(min(count, len(recipes))):
        def utility(rc):
            cost = 0.
            for k, idx in enumerate(rc):
                if idx >= 0:
                    cost += modes[k][idx][0]+.36*((k, idx) in used)
            return cost
        rc = min(recipes, key=utility)
        yield rc
        used.update(enumerate(rc))
        recipes.remove(rc)


def drafts(reference, center, bank, *, count=8):
    if (center.shape != (512, 512, 3) or center.dtype != np.uint8 or not isinstance(count, int)
            or not 1 <= count <= 12 or reference.shape not in ((16, 16), (32, 32), (64, 64))
            or not np.isfinite(reference).all()):
        raise ValueError("Invalid face, sampling budget or observation")
    pitch = 512//len(reference)
    gray = _gray(center)
    base = gray-cv2.GaussianBlur(gray, (0, 0), pitch*.50)
    modes = [bank.modes(np.float32(reference), region, min(count, 6)) for region in REGIONS]
    masks = [_window(box) for box in REGIONS]
    for rc in _recipes(modes, count):
        delta = np.zeros_like(base)
        recipe = []
        for idx, rows, box, mask in zip(rc, modes, REGIONS, masks):
            if idx < 0:
                continue
            cost, number, before, high, _ = rows[idx]
            roi = np.s_[box[0]:box[1], box[2]:box[3]]
            amount = np.clip(1.04-cost*.67, .52, .94)
            delta[roi] += mask*amount*(high-base[roi])
            recipe.append((number, before, cost))
        pic = np.uint8(np.rint(np.clip(center+delta[..., None], 0., 255.)))
        yield pic, recipe


def render(raw, center, bank, *, count=8):
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    if not camera.contains(raw, center):
        raise ValueError("Inconsistent anchor")
    for pic, recipe in drafts(_gray(raw), center, bank, count=count):
        error = float(np.mean((np.float32(camera.forward(pic))-raw)**2)**.5)
        pic = camera.project_smooth(raw, pic)
        if not camera.contains(raw, pic):
            raise ArithmeticError("Block projection failed")
        yield pic, error, recipe
