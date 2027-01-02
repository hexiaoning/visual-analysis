"""Learn local texture options from separate portraits, conserving all block sums."""
from math import prod
import cv2
import numpy as np
from portrait_independent_parts_1146 import PortraitFamily
from portrait_feature_fidelity_1051 import camera_for


def regions():
    # Leave a four-pixel halo on every side for the fine-band audit.
    for y in range(192, 416, 32):
        left, right = (128, 384) if y < 288 else (192, 320) if y < 352 else (176, 336)
        for x in range(left, right, 32):
            yield x+4, y+4, x+28, y+28


def blocks(x):
    return x.reshape(-1, 2, 12, 2, 12).transpose(0, 1, 3, 2, 4).reshape(-1, 4, 144)


def conserve(base, residual):
    """Apply bounded integer luminance increments with zero sum in each quadrant."""
    if (base.shape != (24, 24, 3) or base.dtype != np.uint8
            or residual.ndim != 3 or residual.shape[1:] != base.shape[:2]
            or not len(residual) or not np.isfinite(residual).all()):
        raise ValueError('invalid patch')
    y, x = np.indices((24, 24), dtype='f')
    w = np.minimum(1., np.minimum.reduce([x, y, 23-x, 23-y])/3.)
    weight = blocks(w)
    # Symmetric headroom allows the weighted mean to be subtracted even at saturation.
    bound = blocks(np.minimum(base.min(2), 255-base.max(2))).astype('f')
    scale = weight*np.minimum(1., bound/52.)
    a = blocks(np.clip(residual, -26., 26.))
    mean = (a*scale).sum(-1, keepdims=True)/np.maximum(scale.sum(-1, keepdims=True), 1.e-8)
    increments = (a-mean)*scale
    total = np.rint(np.cumsum(increments, axis=-1, dtype='d'))
    total[..., -1] = 0
    delta = np.diff(total, axis=-1, prepend=0).astype('int16')
    delta = delta.reshape(-1, 2, 2, 12, 12).transpose(0, 1, 3, 2, 4).reshape(-1, 24, 24)
    result = base+delta[..., None]
    if result.min() < 0 or result.max() > 255:
        raise ArithmeticError('unsafe increment')
    return result.astype('uint8')


def descriptor(patches):
    grid = patches.reshape(-1, 8, 4, 8, 4).mean((2, 4), dtype='f')
    centered = grid-grid.mean((1, 2), keepdims=True)
    return centered/np.sqrt(25.+(centered**2).mean((1, 2), keepdims=True))


class Dictionary:
    def __init__(self, crops):
        if (crops.ndim != 3 or crops.shape[1:] != (288, 320)
                or crops.dtype != np.uint8 or len(crops) < 8):
            raise ValueError('expected at least eight aligned grayscale training crops')
        self.entries = []
        for x, y, r, b in regions():
            # Multiple phases at the same anatomical location.
            patches = np.concatenate([crops[:, y-164+dy:b-156+dy, x-100+dx:r-92+dx]
                                      for dy, dx in
                                      [(0, 0), (0, 3), (0, -3), (3, 0), (-3, 0)]])
            self.entries.append((descriptor(patches), patches))

    def alternatives(self, base, count):
        gray = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
        coarse = cv2.GaussianBlur(gray.astype('f'), (0, 0), 3.)
        for (x, y, r, b), (codes, patches) in zip(regions(), self.entries):
            target = descriptor(gray[y-4:b+4, x-4:r+4])[0]
            dist = ((codes-target)**2).mean((1, 2))
            ids = np.argsort(dist, kind='stable')[:count]
            chosen = patches[ids].astype('f')
            detail = np.stack([p-cv2.GaussianBlur(p, (0, 0), 3.) for p in chosen])[:, 4:28, 4:28]
            old = gray[y:b, x:r]-coarse[y:b, x:r]
            gain = np.sqrt((old.var()+9.)/(detail.var((1, 2), keepdims=True)+9.))
            correction = .85*(detail*np.clip(gain, .4, 2.)-old)
            # First option is always the unmodified base. Second is a local mean.
            yield conserve(base[y:b, x:r], np.concatenate([np.zeros_like(correction[:1]),
                           correction[:8].mean(0, keepdims=True), correction]))


class CellFamily(PortraitFamily):
    def __init__(self, obs, prior, dictionary, count=64):
        if type(count) is not int or count < 8 or count > len(dictionary.entries[0][0]):
            raise ValueError('invalid option count')
        if obs.shape != (32, 32, 3):
            raise ValueError('expected a 32 pixel observation')
        self.base = camera_for(obs).project_smooth(obs, prior)
        self.boxes = tuple(regions())
        self.parts = list(dictionary.alternatives(self.base, count))
        self.size = prod(map(len, self.parts))

def microcells():
    for y in range(192, 432, 16):
        left, right = (128, 384) if y < 288 else (192, 320) if y < 336 else (176, 336)
        for x in range(left, right, 16):
            yield x, y, x+16, y+16


def balanced(base, residual):
    """Quantize zero-sum edits within a complete sensor cell, locking the border."""
    if (base.shape != (16, 16, 3) or base.dtype != np.uint8 or residual.ndim != 3
            or residual.shape[1:] != (16, 16) or not np.isfinite(residual).all()):
        raise ValueError('invalid cell')
    v, u = np.indices((16, 16), dtype='f')
    window = np.minimum(1., np.minimum.reduce([u, v, 15-u, 15-v])/2.)
    bound = np.minimum(base.min(2), 255-base.max(2))
    scale = window*np.minimum(1., bound/64.)
    x = np.clip(residual, -32., 32.)
    delta = scale*(x-(x*scale).sum((1, 2), keepdims=True)/max(scale.sum(), 1.e-8))
    sums = np.rint(np.cumsum(delta.reshape(len(x), -1), axis=1))
    sums[:, -1] = 0
    change = np.diff(sums, axis=1, prepend=0).reshape(x.shape)
    out = base+change[..., None]
    if out.min() < 0 or out.max() > 255:
        raise ArithmeticError('unsafe cell')
    return out.astype('uint8')


class CellBook:
    """Each option is frozen before any reference is loaded; phases have disjoint halos."""
    def __init__(self, obs, prior, crops, count=32):
        if (obs.shape != (32, 32, 3) or crops.ndim != 3 or crops.dtype != np.uint8
                or crops.shape[1:] != (288, 320) or not 1 <= count <= len(crops)):
            raise ValueError('invalid observations or dictionary')
        self.base = camera_for(obs).project_smooth(obs, prior)
        self.boxes = tuple(microcells())
        y0 = cv2.cvtColor(self.base, cv2.COLOR_BGR2GRAY)
        mean = cv2.GaussianBlur(y0.astype('f'), (0, 0), 3.)
        self.parts = []
        for x, y, r, b in self.boxes:
            src = crops[:, y-168:b-152, x-104:r-88]
            target = descriptor(y0[y-8:b+8, x-8:r+8])[0]
            diff = descriptor(src)-target
            ids = np.argsort((diff**2).mean((1, 2)), kind='stable')[:count]
            a = src[ids].astype('f')
            band = np.stack([p-cv2.GaussianBlur(p, (0, 0), 3.) for p in a])[:, 8:24, 8:24]
            old = y0[y:b, x:r]-mean[y:b, x:r]
            gain = np.sqrt((old.var()+16.)/(band.var((1, 2), keepdims=True)+16.))
            residual = band*np.clip(gain, .4, 2.)-old
            self.parts.append(balanced(self.base[y:b, x:r],
                                      np.concatenate([np.zeros_like(residual[:1]), residual])))
        self.size = prod(map(len, self.parts))

    def phase(self, index, background):
        if index not in range(4) or background.shape != self.base.shape:
            raise ValueError('invalid phase')
        family = PortraitFamily.__new__(PortraitFamily)
        family.base = background.copy()
        active = [j for j, (x, y, _, _) in enumerate(self.boxes)
                  if (x//16)%2+2*((y//16)%2) == index]
        family.boxes = tuple(self.boxes[j] for j in active)
        family.parts = [self.parts[j] for j in active]
        return family

    decode = PortraitFamily.decode

def phase_options(book, bank, steps=(0, -2, 2, -4, 4)):
    """Add rephased inner texture without moving the observed cell means."""
    if (bank.shape != (5, 512, 512, 3) or bank.dtype != np.uint8 or not steps
            or any(type(s) is not int or abs(s) > 8 for s in steps)):
        raise ValueError('expected five generated portraits')
    gray = np.stack([cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in bank]).astype('f')
    anchor = cv2.cvtColor(book.base, cv2.COLOR_BGR2GRAY).astype('f')
    parts = []
    for opts, (x, y, r, b) in zip(book.parts, book.boxes):
        raw = np.concatenate([gray[:, y+dy:b+dy, x+dx:r+dx]
                              for dy in steps for dx in steps])
        extra = balanced(book.base[y:b, x:r], raw-anchor[y:b, x:r])
        parts.append(np.concatenate([opts, extra]))
    import copy
    out = copy.copy(book)
    out.parts = parts
    out.size = prod(map(len, parts))
    return out

def propose(book, obs):
    """Infer texture preferences from one low-resolution image and adjacent contours."""
    if obs.shape != (32, 32, 3) or obs.dtype != np.uint8:
        raise ValueError('expected a 32 pixel observation')
    measured = cv2.resize(cv2.cvtColor(obs, cv2.COLOR_BGR2GRAY).astype('f'),
                          (512, 512), interpolation=cv2.INTER_CUBIC)
    prior = cv2.cvtColor(book.base, cv2.COLOR_BGR2GRAY).astype('f')
    guide = measured + prior-cv2.GaussianBlur(prior, (0, 0), 6.)
    addresses = [[], [], []]
    for options, (x, y, r, b) in zip(book.parts, book.boxes):
        stack = cv2.cvtColor(options.reshape(-1, 16, 3), cv2.COLOR_BGR2GRAY)
        stack = stack.reshape(-1, 16, 16).astype('f')
        # Match slope across all four seams. The outermost pixel stays fixed.
        pad = np.broadcast_to(prior[y-1:b+1, x-1:r+1], (len(stack), 18, 18)).copy()
        pad[:, 1:17, 1:17] = stack
        seam = sum((np.diff(side[:, :, :3], n=2, axis=2)**2).mean((1, 2))
                   for side in (pad, pad[:, :, ::-1], pad.transpose(0, 2, 1),
                               pad[:, ::-1].transpose(0, 2, 1)))
        low = stack.reshape(-1, 4, 4, 4, 4).mean((2, 4))
        target = guide[y:b, x:r].reshape(4, 4, 4, 4).mean((1, 3))
        target += low[0].mean()-target.mean()
        cost = ((low-target)**2).mean((1, 2))+.025*seam
        first = int(cost.argmin())
        # Retain a contrasting local explanation only among competitive options.
        gap = ((stack-stack[first])**2).mean((1, 2))
        second = int(np.argmax(np.where(cost <= cost[first]*1.4+4., gap, -1.)))
        addresses[0].append(first)
        addresses[1].append(second)
        addresses[2].append(int(np.argmin(cost[1:49]))+1)
    return [book.decode(ids) for ids in addresses]