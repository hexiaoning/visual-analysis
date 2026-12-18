"""Four coupled facial detail hypotheses and exposure-conditioned decoding."""
import cv2
import numpy as np

import portrait_local_eigenmodes as local
from portrait_detail_branches import restore
from portrait_phase_correction import project_face
from portrait_preimage import BlockMeanCamera

LABELS = ('coupled-a', 'coupled-b', 'coupled-c', 'coupled-d')


def _standardized(values, kernel):
    # Remove the part of the training labels predicted by the coarse input.
    z = (values-values.mean(0))/np.maximum(values.std(0), 1.e-5)
    z = np.clip(z, -2.5, 2.5)
    z -= z.mean(0)
    z -= kernel@np.linalg.solve(kernel+.45*np.eye(len(z)), z)
    return z/np.maximum(z.std(0), .3)


def _paired(bank, raw, box, count):
    faces, labels = bank
    patches, query, scale, ids, flip = local._neighbors(faces, raw, box, count, provenance=True)
    values = np.asarray(labels, float)[ids].copy()
    values[flip, 6] *= -1
    values[flip, 9] *= -1
    mean, residual, kernel, mask = local._residuals(patches, query, scale)
    return mean, residual, mask, _standardized(values, kernel), scale.item()


def _commands(z):
    # A regular tetrahedron in three coupled axes. Contrast, illumination
    # and pose do not enter the commands.
    axes = np.zeros((3, 12))
    axes[0, [0, 1, 6]] = (1., -.32, .3)
    axes[1, [2, 3, 5]] = (.9, -.45, .55)
    axes[2, [4, 8, 5]] = (.9, .6, -.3)
    covariance = z.T@z/len(z)
    directions = axes@covariance
    directions[:, 9:] = 0.
    directions /= np.maximum(.4, np.linalg.norm(directions, axis=1, keepdims=True))
    simplex = np.array(((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)))
    return np.clip(3.25*simplex@directions, -4., 4.)


def variations(raw, bank):
    obs = local._luma(raw)
    faces, labels = bank
    if (not isinstance(faces, np.ndarray) or faces.dtype != np.uint8 or faces.ndim != 3
            or faces.shape[1:] != (128, 128) or len(faces) < 72 or
            np.shape(labels) != (len(faces), 12) or not np.isfinite(labels).all()):
        raise ValueError('Expected at least 72 paired faces and finite labels')
    _, _, _, z, _ = _paired(bank, obs, (7, 25, 8, 27), 72)
    commands = _commands(z)
    total = np.zeros((4, 128, 128), np.float32)
    mass = np.zeros((128, 128), np.float32)
    smooth = cv2.resize(obs, (128, 128), interpolation=cv2.INTER_CUBIC)
    for box, columns in zip(local.REGIONS, ((0, 1, 6, 7), (2,), (3, 4, 5, 8))):
        l, r, t, b = box
        area = np.s_[t*4:b*4, l*4:r*4]
        mean, residual, window, z, scale = _paired(bank, obs, box, 56)
        beta = np.linalg.solve(z.T@z+.20*len(z)*np.eye(12), z.T@residual)
        offset = commands[:, columns]@beta[list(columns)]
        energy = np.sqrt(np.mean((offset*window.ravel())**2, axis=1, keepdims=True))
        offset *= np.minimum(1., (.23*scale+1.)/np.maximum(energy, .1))
        estimate = (mean+offset).reshape(4, *window.shape)+smooth[area]
        total[:, area[0], area[1]] += window*estimate
        mass[area] += window
    return total/np.maximum(mass, 1.e-6), np.minimum(1., mass)


def expose(guide):
    # Raise dark neighborhoods without changing chroma at the same location.
    light = cv2.cvtColor(guide, cv2.COLOR_BGR2GRAY).astype('f')
    broad = cv2.GaussianBlur(light, (0, 0), 26.)
    lift = np.clip(122.-broad, 0., 96.)*.54
    gain = np.clip((120.-broad)/100., 0., 1.)*.30
    change = lift+gain*(light-broad)
    return np.clip(np.rint(guide+change[..., None]), 0., 255.).astype(np.uint8)


def guides(raw, original, bank):
    if not BlockMeanCamera(16).contains(raw, original):
        raise ValueError('Unregistered initial prediction')
    target, weight = variations(raw, bank)
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    base = cv2.resize(gray.astype('f'), (128, 128), interpolation=cv2.INTER_AREA)
    for plane in target:
        delta = np.clip((plane-base)*weight, -48., 48.)
        high = cv2.resize(delta, (512, 512), interpolation=cv2.INTER_CUBIC)
        draft = np.clip(np.rint(original+high[..., None]), 0., 255.).astype(np.uint8)
        yield project_face(raw, original, draft)


def additions(raw, anchor, bank, upsample, decode):
    original = restore(raw, upsample)
    for view in guides(raw, original, bank):
        generated = decode(expose(view))
        # Refit the lighting against the unaltered measured block means.
        yield project_face(raw, anchor, generated)


def select(pics, infer):
    import portrait_appearance_separation as selection
    if len(pics) != 13:
        raise ValueError('Expected nine original and four coupled proposals')
    record = selection.choose(pics, infer)
    good = [d['eligible'] for d in record['diagnostics']]
    d, e = [np.asarray(record[key]) for key in ('distances', 'edges')]
    old = selection.representatives(good[:9], d[:9, :9], e[:9, :9])
    # The original set is always feasible under these identical gates.
    same = selection.representatives(good, d, e, len(old), exact=True)
    return dict(record, old=old, equal=same)


def predict(raw, bank, upsample, decode, infer):
    import portrait_aperture_regression as aperture
    import portrait_appearance_separation as selection
    parents = list(aperture.predict(raw, bank, upsample, decode))
    pics = parents+list(selection.variants(raw, parents))
    pics.extend(additions(raw, parents[0], bank, upsample, decode))
    labels = selection.LABELS+LABELS
    return [(labels[i], pics[i]) for i in select(pics, infer)['ids']]
