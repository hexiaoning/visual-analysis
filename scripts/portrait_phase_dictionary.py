"""Within-block phase hypotheses from paired, aligned, high-resolution face regions."""
import cv2
import numpy as np

from portrait_preimage import BlockMeanCamera

CAMERA = BlockMeanCamera(16)
# Observed units, left, right, top, bottom. Always keep the two eyes together.
REGIONS = ((9, 23, 12, 17), (10, 22, 19, 25))
OFFSETS = tuple(range(-12, 13, 4))


def crop(pic):
    if not isinstance(pic, np.ndarray) or pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
        raise ValueError("Expected a full aligned training portrait")
    return cv2.cvtColor(pic[176:416, 128:384], cv2.COLOR_BGR2GRAY)


def _windows(tiles):
    # Compute the actual mean of each displaced integer block, not the
    # interpolation of an existing tiny image.
    grid = np.array([(a, b) for a in OFFSETS for b in OFFSETS])
    y = grid[:, 0, None, None]+16+16*np.arange(tiles.shape[1]//16-2)[None, :, None]
    x = grid[:, 1, None, None]+16+16*np.arange(tiles.shape[2]//16-2)[None, None, :]
    planes = []
    for face in tiles:
        for t in (face, face[:, ::-1]):
            avg = cv2.boxFilter(t, cv2.CV_32F, (16, 16), anchor=(0, 0))
            planes.append(avg[y, x])
    return np.stack(planes).reshape(len(tiles), 2*len(grid), y.shape[1], x.shape[2])


def _features(grid):
    # Luminance and signed contour gradients, with a noise floor to
    # avoid boosting near-flat observations.
    x = np.asarray(grid, np.float32).reshape(-1, *grid.shape[-2:])
    mean = x.mean((1, 2), keepdims=True)
    scale = np.sqrt(64.+((x-mean)**2).mean((1, 2), keepdims=True))
    z = (x-mean)/scale
    parts = [z, .60*np.diff(z, axis=1), .44*np.diff(z, axis=2)]
    return np.concatenate([p.reshape(len(z), -1) for p in parts], 1), scale.ravel()


def _ramp(h, w):
    y, x = np.indices((h, w), dtype=np.float32)
    edge = np.minimum.reduce((y, x, h-1-y, w-1-x))
    r = np.clip((edge-4.)/15., 0., 1.)
    return r*r*(3.-2.*r)


def _band(x, sigma):
    return x-cv2.GaussianBlur(x, (0, 0), sigma, borderType=cv2.BORDER_REFLECT101)


class Dictionary:
    def __init__(self, crops):
        if (not isinstance(crops, np.ndarray) or crops.ndim != 3 or crops.shape[1:] != (240, 256)
                or crops.dtype != np.uint8 or len(crops) < 24):
            raise ValueError('Expected at least 24 aligned training crops')
        self.crops = crops
        self.regions = []
        for l, r, t, b in REGIONS:
            tiles = crops[:, 16*(t-12):16*(b-10), 16*(l-9):16*(r-7)]
            windows = _windows(tiles)
            feats, scales = _features(windows)
            self.regions.append((tiles, feats, scales))

    def nearest(self, observation, region):
        tiles, feats, scales = self.regions[region]
        l, r, t, b = REGIONS[region]
        query, contrast = _features(observation[t:b, l:r])
        delta = feats-query
        dist = np.einsum('ij,ij->i', delta, delta)/feats.shape[1]
        dist += .12*np.log(scales/contrast[0])**2
        # One vote per training face, even if it matches at several phases.
        table = dist.reshape(len(tiles), -1)
        shift = table.argmin(1)
        best = np.argsort(table.min(1), kind='stable')[:24]
        idx = best*table.shape[1]+shift[best]
        high = []
        for j in best:
            flip, offset = divmod(int(shift[j]), len(OFFSETS)**2)
            dy, dx = divmod(offset, len(OFFSETS))
            u, v = 16+OFFSETS[dy], 16+OFFSETS[dx]
            patch = tiles[j, :, ::-1] if flip else tiles[j]
            high.append(patch[u:u+16*(b-t), v:v+16*(r-l)])
        gain = np.clip(contrast[0]/scales[idx], .5, 1.75)
        return np.float32(high)*gain[:, None, None], feats[idx], query, dist[idx], best, shift[best]

    def fields(self, observation, region):
        high, low, query, costs, best, index = self.nearest(observation, region)
        n = len(high)
        # Use only spatial detail. Regress it locally on the small observation
        # to remove residual phase mismatch, then sample conditional variation.
        band = np.stack([_band(v, 5.5) for v in high])
        x = low-low.mean(0)
        gram = (x@x.T)/x.shape[1]
        inv = np.linalg.solve(gram+.18*np.eye(n), np.eye(n))
        beta = (query-low.mean(0))@x.T@inv/x.shape[1]
        y = band.reshape(n, -1)
        avg = y.mean(0)
        residual = y-avg
        center = (avg+beta@residual).reshape(band.shape[1:])
        errors = (.18*inv@residual).reshape(band.shape)
        # Keep spatial correlations in the residuals. Select distinct modes
        # via farthest-point sampling with a penalty for weak observation fit.
        signatures = np.stack([cv2.resize(q, (32, 16), interpolation=cv2.INTER_AREA) for q in errors])
        vec = signatures.reshape(n, -1)
        vec /= np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1.e-6)
        spread = np.ones(n)
        rank = []
        for _ in range(8):
            utility = spread*np.exp(-2.*(costs-costs[0]))
            utility[rank] = -1.
            j = int(utility.argmax())
            rank.append(j)
            spread = np.minimum(spread, np.maximum(0., 1.-vec@vec[j]))
        return center.astype('f'), np.float32(errors[rank]), [
            dict(sample=int(best[i]), offset=int(index[i]), cost=float(costs[i])) for i in rank]


def render(raw, base, fields, a, b, strength):
    if (np.shape(raw) != (32, 32, 3) or not CAMERA.contains(raw, base)
            or not 0. <= strength <= 1. or len(fields) != 2):
        raise ValueError('Bad observation, anchor or detail gain')
    result = base.copy()
    for region, (l, r, t, bottom) in enumerate(REGIONS):
        mean, residuals, _ = fields[region]
        j = (a, b)[region]
        if type(j) is not int or not -1 <= j < len(residuals):
            raise ValueError('Bad mode')
        box = np.s_[t*16:bottom*16, l*16:r*16]
        source = base[box]
        target = mean if j == -1 else mean+residuals[j]
        if target.shape != source.shape[:2] or not np.isfinite(target).all():
            raise ValueError('Bad texture')
        light = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY).astype('f')
        band = _band(light, 5.5)
        window = _ramp(*light.shape)
        # Do not increase energy simply because a donor is more contrasty.
        target *= 1. if j == -1 else min(1.25, (.8+band.std())/(.8+target.std()))
        change = window*strength*np.clip(target-band, -65., 65.)
        draft = np.rint(source.astype('f')+change[..., None]).clip(0, 255).astype('u1')
        result[box] = CAMERA.project_smooth(raw[t:bottom, l:r], draft,
                                            preserve=window == 0., feather=6.)
    return result


def variants(raw, parents, prior):
    if (len(parents) != 5 or np.shape(raw) != (32, 32, 3)
            or not all(CAMERA.contains(raw, p) for p in parents)):
        raise ValueError('Expected five aligned parents from one observation')
    gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype('f')
    fields = [prior.fields(gray, j) for j in range(2)]
    for i in range(12):
        if i < 4:
            # A small posterior correction for each central expression.
            k, a, b, weight = i, -1, -1, .32
        else:
            h = i-4
            k, a, b, weight = h % 5, h, (3*h) % 8, (.54 if h < 4 else .70)
        plan = dict(parent=k, gain=weight, modes=[a, b],
                    sources=[None if j < 0 else q[2][j] for j, q in zip((a, b), fields)])
        yield render(raw, parents[k], fields, a, b, weight), plan
