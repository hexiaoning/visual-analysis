"""Replayable full portraits from a compact catalog of compatible facial bands."""
from itertools import combinations
from numbers import Integral

import cv2
import numpy as np

import portrait_aperture_regression as aperture
import portrait_appearance_separation as separation
import portrait_shape_atlas as atlas
import portrait_shape_statistics as shape
from portrait_preimage import BlockMeanCamera
from portrait_visible_expansion import expand


LIMITS = (128, 256, 320, 416)
LEFT, RIGHT = 128, 384
STRIPS = tuple(np.s_[lo:hi, LEFT:RIGHT] for lo, hi in zip(LIMITS, LIMITS[1:]))
CAMERA = BlockMeanCamera(16)


def _check(raw, anchor):
    if (not isinstance(raw, np.ndarray) or raw.shape != (32, 32, 3) or raw.dtype != np.uint8
            or not isinstance(anchor, np.ndarray) or anchor.shape != (512, 512, 3)
            or anchor.dtype != np.uint8 or not CAMERA.contains(raw, anchor)):
        raise ValueError("Inconsistent aligned observation and anchor")


class Catalog:
    """Each strip swaps whole sensor blocks, with a common rim on all four sides."""

    def __init__(self, raw, anchor, strips):
        _check(raw, anchor)
        if len(strips) != 3:
            raise ValueError("Expected three collections of segments")
        self.anchor = anchor.copy()
        self.raw = raw.copy()
        self.strips = tuple(np.array(x, copy=True) for x in strips)
        self.shape = tuple(len(x) for x in self.strips)
        for i, bank in enumerate(self.strips):
            if (not 1 <= len(bank) <= 64 or bank.dtype != np.uint8 or
                    bank.shape[1:] != anchor[STRIPS[i]].shape):
                raise ValueError("Invalid segment collection")
            original = anchor[STRIPS[i]]
            obs = raw[LIMITS[i]//16:LIMITS[i+1]//16, LEFT//16:RIGHT//16]
            mask = np.ones(original.shape[:2], bool)
            mask[3:-3, 3:-3] = False
            if (not np.array_equal(bank[0], original) or not np.all(bank[:, mask] == original[mask])
                    or not all(CAMERA.contains(obs, tile) for tile in bank)):
                raise ValueError("Invalid join or segment replay")
            bank.flags.writeable = False
        self.anchor.flags.writeable = self.raw.flags.writeable = False

    def __len__(self):
        return int(np.prod(self.shape))

    def render(self, address):
        if len(address) != 3 or any(isinstance(k, bool) or not isinstance(k, Integral)
                                    or not 0 <= k < n for k, n in zip(address, self.shape)):
            raise ValueError("Invalid catalog address")
        out = self.anchor.copy()
        for i, k in enumerate(address):
            out[STRIPS[i]] = self.strips[i][k]
        return out

    def __iter__(self):
        for address in np.ndindex(self.shape):
            yield address, self.render(address)


def _motions(picture, points):
    """Couple the eyes, vary lids, brow, nostrils, lips and local registration."""
    s = shape.measurements(points)
    basis = atlas._basis(points, s)
    lid = min(2.6, max(0., s[0])*.19)
    gap = min(6., max(0., s[4])*.36)
    for axis in ([lid, 0, 8, 0, gap, 0], [0, 3., 4., 9., 0, 4.]):
        for sign in (-1, 1):
            move = sign*np.array(axis)
            for _ in range(8):
                draft = atlas._warp(picture, basis, move)
                if draft is not None:
                    break
                move *= .70
            if draft is None:
                raise ArithmeticError("Unstable shape deformation")
            yield draft
    for dx, dy in ((-3, 0), (3, 0), (0, -3), (0, 3)):
        yield np.roll(picture, (dy, dx), axis=(0, 1))


def _fit(raw, anchor, draft):
    # Smoothly return to the common decoded face before each possible join.
    region = np.s_[LIMITS[0]:LIMITS[-1], LEFT:RIGHT]
    y, x = np.indices(anchor[region].shape[:2])
    y += LIMITS[0]
    dy = np.minimum.reduce([np.minimum(abs(y-h), abs(y-h+1)) for h in LIMITS])
    edge = np.minimum(dy, np.minimum(x, RIGHT-LEFT-1-x))
    weight = np.clip((edge.astype('f')-3.)/12., 0., 1.)[..., None]
    weight = weight*weight*(3.-2.*weight)
    mixed = np.rint(anchor[region]+weight*(draft[region].astype('f')-anchor[region])).astype('u1')
    obs = raw[LIMITS[0]//16:LIMITS[-1]//16, LEFT//16:RIGHT//16]
    return CAMERA.project_smooth(obs, mixed, preserve=edge < 3, feather=8.)


def build(raw, parents, infer):
    if not 1 <= len(parents) <= 5:
        raise ValueError("Expected one to five registered starting faces")
    start = parents[0]
    result = [[], [], []]
    for pic in parents:
        _check(raw, pic)
        pts = shape.locate(pic, infer)
        for draft in (pic, *_motions(pic, pts)):
            fitted = _fit(raw, start, draft)
            for i, (a, b) in enumerate(zip(LIMITS, LIMITS[1:])):
                tile = fitted[a-LIMITS[0]:b-LIMITS[0]]
                if not any(np.array_equal(other, tile) for other in result[i]):
                    result[i].append(tile.copy())
    return Catalog(raw, start, result)


def _distances(bank):
    signals = []
    for p in bank:
        y = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype('f')
        z = cv2.GaussianBlur(y, (0, 0), .9)-cv2.GaussianBlur(y, (0, 0), 5.)
        signals.append(cv2.resize(z, (64, 24), interpolation=cv2.INTER_AREA).ravel())
    x = np.array(signals, float)
    gram = x@x.T
    d = np.maximum(0., np.diag(gram)[:, None]+np.diag(gram)-2*gram)
    np.fill_diagonal(d, 0.)
    return d/max(1., np.quantile(d, .9))


def shortlist(catalog, count=8):
    """Farthest-first ordering over complete, renderable joint hypotheses."""
    if type(count) is not int or count < 0:
        raise ValueError("Invalid display budget")
    costs = [_distances(bank) for bank in catalog.strips]
    distance = np.full(catalog.shape, np.inf)
    best = (0, 0, 0)
    result = []
    for _ in range(min(count, len(catalog)-1)):
        a, b, c = best
        distance = np.minimum(distance, costs[0][a, :, None, None] +
                              costs[1][b, None, :, None]+costs[2][c, None, None, :])
        best = tuple(map(int, np.unravel_index(distance.argmax(), distance.shape)))
        if distance[best] < 1.e-8:
            break
        result.append(best)
    return result


def select(parents, catalog, infer):
    if len(parents) != 5 or not np.array_equal(parents[0], catalog.anchor):
        raise ValueError("Expected the original five decodes")
    for pic in parents:
        _check(catalog.raw, pic)
    addresses = shortlist(catalog)
    pictures = list(parents)+[catalog.render(a) for a in addresses]
    graph = separation.choose(pictures, infer)
    graph['free'] = graph['ids']
    graph['ids'] = list(graph['core'])
    if len(pictures) == 13:
        graph['expanded'] = expand(graph)
    else:
        keep = graph['ids']
        choices = [j for j, q in enumerate(graph['diagnostics'])
                   if q['eligible'] and all(graph['edges'][j][k] for k in keep)]
        extra = next(group for n in range(len(choices), -1, -1)
                     for group in combinations(choices, n)
                     if all(graph['edges'][i][j] for i, j in combinations(group, 2)))
        graph['expanded'] = keep+list(extra)
    graph['ids'] = graph['expanded'][:5]
    graph['addresses'] = addresses
    return pictures, graph


def predict(raw, bank, upsample, decode, infer, *, high_recall=False):
    """Return screened previews and a separate on-demand research catalog."""
    parents = list(aperture.predict(raw, bank, upsample, decode))
    catalog = build(raw, parents, infer)
    pictures, graph = select(parents, catalog, infer)
    ids = graph['expanded' if high_recall else 'ids']
    return [pictures[i] for i in ids], catalog
