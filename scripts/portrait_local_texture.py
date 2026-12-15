"""Sample alternative fine structures from conditionally matched local texture."""
import cv2
import numpy as np

import portrait_joint_heads as joint


# Aligned 512px coordinates. Treat both eyes as a single region.
REGIONS = ((160, 288, 128, 384), (224, 352, 192, 320), (288, 416, 160, 352))


def _pool(a, block):
    n, height, width = a.shape
    return a.reshape(n, height//block, block, width//block, block).mean((2, 4), dtype=np.float32)


def _window(box):
    top, bottom, left, right = box
    y, x = np.mgrid[top:bottom, left:right]
    if box == REGIONS[0]:
        d = ((abs(x-256)-64)/52.)**2 + ((y-235)/36.)**2
    elif box == REGIONS[1]:
        d = ((x-256)/45.)**2 + ((y-298)/37.)**2
    else:
        d = ((x-256)/75.)**2 + ((y-362)/40.)**2
    ramp = np.minimum.reduce([y-top, bottom-1-y, x-left, right-1-x])/16.
    a = np.clip((1.55-d)*1.25, 0., 1.)*np.clip(ramp, 0., 1.)
    return np.float32(a*a*(3.-2.*a))


def _choose(signatures, cost, count):
    """Greedily cover high-affinity textures, with signed contrast preserved."""
    n = len(cost)
    flat = signatures.reshape(n, -1)
    flat = flat/np.sqrt(np.sum(flat*flat, axis=1, keepdims=True)+1.e-6)
    distance = np.maximum(1.-flat@flat.T, 0.)
    np.fill_diagonal(distance, 0.)
    gap = cost-cost.min()
    weights = np.exp(-gap/max(.035, float(np.median(gap))))
    weights /= weights.sum()
    nearest = np.ones(n, np.float32)*2.
    choices = []
    for _ in range(min(count, n)):
        loss = np.minimum(nearest, distance)@weights+.28*gap
        loss[choices] = np.inf
        j = int(np.argmin(loss))
        choices.append(j)
        nearest = np.minimum(nearest, distance[j])
    return choices


class TextureBank:
    def __init__(self, samples):
        if (samples.ndim != 3 or samples.dtype != np.uint8 or
                samples.shape[1:] != (160, 160) or len(samples) < 16):
            raise ValueError("Expected aligned 160px grayscale crops")
        self.samples = samples
        self.small = _pool(samples, 4)

    def matches(self, raw, box, count):
        side = joint._side(raw)
        top, bottom, left, right = box
        step = 512//side
        y, x = (top-128)//8, (left-96)//8
        h, w = (bottom-top)//8, (right-left)//8
        gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY)
        target = np.float32(gray[top//step:bottom//step, left//step:right//step])
        mask = _window(box)
        visible = cv2.resize(mask, target.shape[::-1], interpolation=cv2.INTER_AREA)
        weights = .2 + visible
        weights /= weights.sum()
        target -= (target*weights).sum()
        power = (target**2*weights).sum()
        if power < 16.:
            return []
        n = len(self.small)
        best = np.full(n, np.inf, np.float32)
        offsets = np.zeros((n, 2), np.int32)
        gains = np.zeros(n, np.float32)
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                windows = self.small[:, y+dy:y+dy+h, x+dx:x+dx+w]
                low = _pool(windows, step//8)
                low -= (low*weights).sum((1, 2), keepdims=True)
                var = (low**2*weights).sum((1, 2))
                gain = np.clip(((low*(target*weights)).sum((1, 2))+20.)/(var+20.), .6, 1.65)
                err = ((low*gain[:, None, None]-target)**2*weights).sum((1, 2))
                cost = err/(power+25.)+.031*np.log(gain)**2+.002*(dx*dx+dy*dy)
                good = cost < best
                best[good], gains[good], offsets[good] = cost[good], gain[good], (dy, dx)
        pool = np.argsort(best, kind='stable')[:24]
        pool = pool[best[pool] < min(.65, best[pool[0]]+.18)]
        if not len(pool):
            return []
        values, features = [], []
        for i in pool:
            dy, dx = offsets[i]
            src = self.samples[i, (y+dy)*4:(y+dy+h)*4, (x+dx)*4:(x+dx+w)*4]
            patch = cv2.resize(np.float32(src), (w*8, h*8), interpolation=cv2.INTER_CUBIC)
            detail = (patch-cv2.GaussianBlur(patch, (0, 0), step*.56))*gains[i]
            f = cv2.GaussianBlur(detail, (0, 0), 1.5)*mask
            features.append(cv2.resize(f, (w*2, h*2), interpolation=cv2.INTER_AREA))
            values.append((detail, float(best[i])))
        return [values[i] for i in _choose(np.stack(features), best[pool], count)]


def drafts(raw, center, bank, count=4, strength=.92):
    """Transfer only high-frequency luminance, leaving chroma and the exterior intact."""
    side = joint._side(raw)
    if (center.shape != (512, 512, 3) or center.dtype != np.uint8 or not 1 <= count <= 8
            or not isinstance(count, int) or not 0. < strength <= 1.):
        raise ValueError("Expected a 512px anchor and one to eight hypotheses")
    gray = cv2.cvtColor(center, cv2.COLOR_BGR2GRAY).astype(np.float32)
    high = gray-cv2.GaussianBlur(gray, (0, 0), .56*512/side)
    patches = [bank.matches(raw, box, count) for box in REGIONS]
    masks = [_window(box) for box in REGIONS]
    used = set()
    for j in range(count):
        pattern = tuple((j*stride)%len(p) if p else -1 for p, stride in zip(patches, (1, -1, 1)))
        if pattern in used or max(pattern) < 0:
            continue
        used.add(pattern)
        delta = np.zeros_like(gray)
        for box, mask, choices, index in zip(REGIONS, masks, patches, pattern):
            if index == -1:
                continue
            sl = np.s_[box[0]:box[1], box[2]:box[3]]
            field, cost = choices[index]
            weight = strength*min(1., 1.24-cost)
            delta[sl] += mask*weight*(field-high[sl])
        out = center+delta[..., None]
        yield np.uint8(np.rint(np.clip(out, 0., 255.)))


def generate(raw, center, bank, restore, **kwargs):
    """Let the generator interpret each texture, never display the matching patch."""
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    if not camera.contains(raw, center):
        raise ValueError("Inconsistent starting point")
    y, x = np.mgrid[:512, :512]
    radius = ((x-256)/130.)**2+((y-290)/118.)**2
    ramp = np.clip((1.39-radius)/.48, 0., 1.)
    alpha = np.float32(ramp*ramp*(3.-2.*ramp))[..., None]
    for draft in drafts(raw, center, bank, **kwargs):
        guide = cv2.resize(draft, (192, 192), interpolation=cv2.INTER_AREA)
        generated = restore(cv2.resize(guide, (512, 512), interpolation=cv2.INTER_CUBIC))
        if generated.dtype != np.uint8 or generated.shape != center.shape:
            raise ValueError("Expected a 512px BGR8 prediction")
        pic = np.uint8(np.rint(center*(1.-alpha)+generated*alpha))
        error = float(np.sqrt(np.mean((np.float32(camera.forward(pic))-raw)**2)))
        projected = camera.project_smooth(raw, pic)
        if not camera.contains(raw, projected):
            raise ArithmeticError("Inexact texture replay")
        yield projected, error
