"""Offline study of subcell registration before exact area-camera projection."""
import ctypes as ct
from pathlib import Path

import cv2
import numpy as np

import portrait_detail_branches as detail
import portrait_expression_sampler as sampler
from portrait_preimage import BlockMeanCamera
from portrait_shape_statistics import locate

NAMES = ('direct', 'mirror', 'guided', 'fitted', 'fitted-mirror', 'fused', 'fused-mirror')


def _check(pic, sizes):
    if (not isinstance(pic, np.ndarray) or pic.dtype != np.uint8 or pic.ndim != 3
            or len(pic) not in sizes or pic.shape != (len(pic), len(pic), 3)):
        raise ValueError('Expected aligned square BGR8 pixels')


def _ptr(dtype):
    return np.ctypeslib.ndpointer(dtype=dtype, flags=('C_CONTIGUOUS', 'ALIGNED'))


class CellFit:
    """Windows x64 bridge. Never load a DLL relative to an input image."""

    def __init__(self, library):
        path = Path(library)
        if not path.is_absolute():
            raise ValueError('Absolute library path required')
        self._library = ct.CDLL(str(path.resolve(strict=True)))
        self._fit = self._library.portrait_cell_fit
        self._fit.argtypes = [ct.c_int, ct.c_double, _ptr(np.uint8), _ptr(np.uint8),
                              _ptr(np.float32), _ptr(np.float64)]
        self._fit.restype = ct.c_int

    def field(self, raw, draft, stiffness=2.):
        _check(raw, (32, 64, 128))
        _check(draft, (512,))
        if not .2 <= stiffness <= 64.:
            raise ValueError('Invalid rigidity')
        displacement = np.empty((512, 512, 2), 'f')
        values = np.empty(3, 'd')
        if self._fit(len(raw), stiffness, np.ascontiguousarray(raw),
                     np.ascontiguousarray(draft), displacement, values):
            raise RuntimeError('Registration failed')
        if (not np.isfinite(displacement).all() or not np.isfinite(values).all()
                or values[1] > values[0]+1.e-8):
            raise ArithmeticError('Invalid registration result')
        return displacement, values.tolist()

    def register(self, raw, draft, stiffness=2.):
        d, scores = self.field(raw, draft, stiffness)
        y, x = np.indices((512, 512), dtype='f')
        pic = cv2.remap(draft, x+d[..., 0], y+d[..., 1], cv2.INTER_CUBIC,
                        borderMode=cv2.BORDER_REPLICATE)
        return pic, dict(objective=scores, rms=float(np.mean(d*d)**.5))


def _fuse(guide, fitted, side):
    # Preserve measured structure up to the sensor bandwidth. Pass only
    # spatially supported finer detail from the registered full-face draft.
    scale = 512./side
    a, b = [cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype('f') for p in (guide, fitted)]

    def smooth(x, sigma):
        return cv2.GaussianBlur(x, (0, 0), sigma)

    ga, gb = [smooth(v, .21*scale)-smooth(v, .76*scale) for v in (a, b)]
    aa, bb, ab = [smooth(q, .8*scale) for q in (ga*ga, gb*gb, ga*gb)]
    correlation = ab/np.sqrt((aa+4.)*(bb+4.))
    gain = np.clip(1.5*correlation-.2, .15, 1.)
    delta = b-a
    add = gain*(delta-smooth(delta, .26*scale))
    return np.clip(np.rint(guide.astype('f')+add[..., None]), 0, 255).astype('u1')


def render(raw, guide, drafts, fit):
    _check(raw, (32, 64, 128))
    _check(guide, (512,))
    if len(drafts) != 2:
        raise ValueError('Two decoder drafts required')
    for p in drafts:
        _check(p, (512,))
    camera = BlockMeanCamera(512//len(raw))
    if not camera.contains(raw, guide):
        raise ValueError('Guide must replay to input')
    aligned, diagnostics = zip(*(fit.register(raw, draft) for draft in drafts))
    images = [*drafts, guide, *aligned, *[_fuse(guide, p, len(raw)) for p in aligned]]
    result = [camera.project_smooth(raw, p) for p in images]
    if not all(camera.contains(raw, q) for q in result):
        raise ArithmeticError('Area replay failed')
    return result, diagnostics


def choose(images, infer, side):
    if side not in (32, 64, 128):
        raise ValueError("Invalid observation size")
    if len(images) != len(NAMES):
        raise ValueError('Missing drafts')
    points = [locate(p, infer) for p in images]
    states, graph = sampler.graph(images, points, cell=512//side)
    # Prioritize corrected drafts. Keep only mutually distinct versions.
    ids = []
    for i in (3, 4, 5, 6, 0, 1, 2):
        if graph['diagnostics'][i]['eligible'] and all(graph['edges'][i][j] for j in ids):
            ids.append(i)
    return dict(**graph, ids=ids, states=states.tolist(), points=np.asarray(points).tolist())


def proposals(raw, upsample, decode, fit, infer):
    """Only raw is an observation. Other arguments are fixed offline operators."""
    _check(raw, (32, 64, 128))
    guide = detail.restore(raw, upsample)
    a = decode(guide.copy()).copy()
    b = cv2.flip(decode(cv2.flip(detail.restore(raw, upsample, 2), 1)), 1)
    images, diagnostics = render(raw, guide, (a, b), fit)
    record = choose(images, infer, len(raw))
    return images, record, diagnostics


def predict(raw, upsample, decode, fit, infer):
    images, record, diagnostics = proposals(raw, upsample, decode, fit, infer)
    return [(NAMES[i], images[i]) for i in record['ids']], dict(**record, fit=diagnostics)
