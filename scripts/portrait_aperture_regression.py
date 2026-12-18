"""Fit semantic changes to subpixel errors after conditioning on a single observation."""
import cv2
import numpy as np

import portrait_local_eigenmodes as local
from portrait_phase_correction import project_face
from portrait_preimage import BlockMeanCamera

LABELS = ('anchor', 'opening+', 'opening-', 'lateral+', 'lateral-')


def _directions(patches, query, scale, labels, region):
    center, residual, kernel, mask = local._residuals(patches, query, scale)
    n = len(patches)
    # Remove the part of each measurement predicted by the observed image.
    z = (labels-labels.mean(0))/np.maximum(labels.std(0), 1.e-4)
    z = np.clip(z, -2.5, 2.5)
    z -= z.mean(0)
    z -= kernel@np.linalg.solve(kernel+.45*np.eye(n), z)
    z /= np.maximum(z.std(0), .3)
    # Partial out correlated illumination, pose and unrelated facial measures.
    beta = np.linalg.solve(z.T@z+.30*n*np.eye(z.shape[1]), z.T@residual)
    if region == 0:
        u, v = beta[0]-.2*beta[1], beta[6]+.28*beta[0]
    elif region == 1:
        u, v = -.40*beta[2], .55*beta[2]
    else:
        u, v = beta[4]+.35*beta[8], beta[5]+.45*beta[8]-.35*beta[4]
    # Limit extreme contrast in uncertain patches. No reference at prediction time.
    def bounded(line):
        energy = np.mean((line*mask.ravel())**2)**.5
        return line*min(4., .20*scale.item()/max(energy, .1))
    return np.stack([center, bounded(u), bounded(v)]).reshape(3, *mask.shape)*mask, mask


def innovations(raw, bank, *, count=56):
    obs = local._luma(raw)
    training, labels = bank
    if (not isinstance(training, np.ndarray) or training.dtype != np.uint8
            or training.ndim != 3 or training.shape[1:] != (128, 128)
            or type(count) is not int or not 24 <= count <= len(training)
            or np.shape(labels) != (len(training), 12) or not np.isfinite(labels).all()):
        raise ValueError('Expected paired luminance grids and 12 finite measurements')
    total = np.zeros((3, 128, 128), np.float32)
    mass = np.zeros((128, 128), np.float32)
    for index, box in enumerate(local.REGIONS):
        l, r, t, b = box
        patches, query, scale, ids, reflected = local._neighbors(
            training, obs, box, count, provenance=True)
        values = np.asarray(labels, float)[ids].copy()
        values[reflected, 6] *= -1
        values[reflected, 9] *= -1
        signals, window = _directions(patches, query, scale, values, index)
        total[:, t*4:b*4, l*4:r*4] += signals
        mass[t*4:b*4, l*4:r*4] += window
    divisor = np.maximum(1., mass)
    return total/divisor, mass/divisor


def guides(raw, original, bank):
    if not BlockMeanCamera(16).contains(raw, original):
        raise ValueError('Unregistered initial reconstruction')
    (mean, a, b), mask = innovations(raw, bank)
    smooth = cv2.resize(local._luma(raw), (128, 128), interpolation=cv2.INTER_CUBIC)
    base = cv2.cvtColor(cv2.resize(original, (128, 128), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2GRAY).astype('f')
    # Retain the original prediction where the local estimate is uncertain.
    correction = .55*(mean+(smooth-base)*mask)
    for offset in (a, -a, b, -b):
        delta = np.clip(correction+offset, -48., 48.)
        high = cv2.resize(delta, (512, 512), interpolation=cv2.INTER_CUBIC)
        draft = np.rint(original+high[..., None]).clip(0, 255).astype(np.uint8)
        yield project_face(raw, original, draft)


def predict(raw, bank, upsample, decode):
    return local._decode(raw, bank, upsample, decode, guides)
