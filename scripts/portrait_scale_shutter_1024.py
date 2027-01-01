"""Estimate exposure variations with local contrast normalization on two sampling grids."""
import cv2
import numpy as np

from portrait_joint_shutter_1021 import predict
from portrait_supported_crop import supported_crop
from portrait_guided_phase import edge_strength
from portrait_echo_1008 import fit
from portrait_retain_anchor import distinct_views
from portrait_aligned_novelty_1020 import prune


def channels(frame):
    if frame.dtype != np.uint8 or frame.shape not in ((448, 448, 3), (512, 512, 3)):
        raise ValueError("Expected 448px sensor or 512px aligned BGR8 crop")
    y = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype('f')
    band = y-cv2.blur(y, (5, 5), borderType=cv2.BORDER_CONSTANT)
    scale = np.sqrt(4.+cv2.blur(band*band, (9, 9), borderType=cv2.BORDER_CONSTANT))
    return np.stack([y, 12.*band/scale])


def residual(frame, net):
    x = channels(frame)
    z = predict(x, net)
    if z.shape != (3, *frame.shape[:2]) or not np.isfinite(z).all():
        raise ValueError('Invalid exposure output')
    return z-x[0]


def merge(native, aligned):
    if native.shape != (3, 512, 512) or aligned.shape != native.shape:
        raise ValueError('Expected two aligned triples')
    inner = np.s_[188:414, 124:388]
    if ((native[0]-native[2])[inner]*(aligned[0]-aligned[2])[inner]).sum() < 0:
        native = native[::-1]
    # Use native predictions for coarse contours and aligned ones for fine structure.
    return np.stack([b+cv2.GaussianBlur(a-b, (0, 0), 1.65) for a, b in zip(native, aligned)])


def reconstruct(frame, matrix, nets):
    if frame.shape != (448, 448, 3):
        raise ValueError('Expected one 448px observation')
    raw, support = supported_crop(frame, matrix)
    native = np.stack([cv2.warpAffine(d, matrix, (512, 512)) for d in residual(frame, nets[0])])
    delta = merge(native, residual(raw, nets[1]))
    y, x = np.indices(support.shape, dtype='f')
    mask = np.clip(np.minimum.reduce([x-48., 464.-x, y-64., 488.-y])/60., 0., 1.)
    mask *= cv2.blur(cv2.erode(support, np.ones((17, 17), 'uint8')), (15, 15))
    results = []
    for d in delta:
        change = d-cv2.GaussianBlur(d, (0, 0), 14.)
        z = raw.astype('f')+(mask*change)[..., None]
        results.append(np.clip(np.rint(z), 0, 255).astype('uint8'))
    return raw, results


def infer(frame, matrix, nets, detect):
    raw, pics = reconstruct(frame, matrix, nets)
    replay = [fit(raw, p) for p in pics]
    edges = [float(edge_strength(p)) for p in pics]
    scores = [float(detect(p)) for p in pics]
    base = float(edge_strength(raw))
    eligible = [e >= base and d >= .32 and min(r['eye'], r['train']) >= .55
                for e, d, r in zip(edges, scores, replay)]
    different = distinct_views(pics, raw)
    kept = []
    for j in (0, 2, 1) if eligible[0] and eligible[2] and different(0, 2) else (1, 0, 2):
        if eligible[j] and all(different(i, j) for i in kept):
            kept.append(j)
    return pics, dict(ids=prune(pics, kept), eligible=eligible, edge=edges,
                      eye=[r['eye'] for r in replay], detection=scores, input_edge=base)


def restore_parts(aligned, prior):
    """Balance source and prior structure independently in each frequency band."""
    def gray(im):
        if im.dtype != np.uint8 or im.shape != (512, 512, 3):
            raise ValueError("Expected aligned BGR8")
        return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype('f')

    def avg(x):
        return cv2.boxFilter(x, -1, (39, 39))

    x, y = gray(aligned), gray(prior)
    if x.min() == x.max():
        return prior.copy()
    delta = np.zeros_like(y)
    for sigma in (1.2, 2.8, 6., 12.):
        a, b = [cv2.GaussianBlur(t, (0, 0), sigma) for t in (x, y)]
        u, v = x-a, y-b
        e, f = avg(u*u), avg(v*v)
        cosine = avg(u*v)/np.sqrt((e+.25)*(f+.25))
        ratio = np.sqrt((e+.25)/(f+.25))
        # Keep the generated contour when the input carries almost no transition.
        alpha = np.clip((ratio-.20)*1.15+.25*cosine, .0, .95)
        signal = u*np.clip(1./ratio, .7, 2.2)
        delta += alpha*(signal-v)
        x, y = a, b
    yy, xx = np.indices(y.shape, dtype='f')
    mask = np.clip(np.minimum.reduce((xx-64, 448-xx, yy-112, 464-yy))/60., 0., 1.)
    return np.clip(np.rint(prior.astype('f')+(mask*delta)[..., None]), 0, 255).astype('uint8')


def refine(raw, estimates, prior):
    """Consider only reconstructions supported by the same observed image."""
    if len(estimates) != 3:
        raise ValueError("Expected three exposures")
    pics = [restore_parts(pic, prior) for pic in estimates]
    replay = [fit(raw, pic) for pic in pics]
    base = float(edge_strength(prior))
    edges = [float(edge_strength(pic)) for pic in pics]
    different = distinct_views(pics, raw)
    ids = []
    for j in (1, 0, 2):
        if (edges[j] >= .9*base and min(replay[j]['eye'], replay[j]['train']) >= .55
                and all(different(i, j) for i in ids)):
            ids.append(j)
    return pics, dict(ids=prune(pics, ids), edge=edges, eye=[r['eye'] for r in replay])


def cross_select(raw, estimates, prior, detected, detect):
    """Select across sensor and prior-assisted banks, vetoing residual duplicates."""
    mixed, info = refine(raw, estimates, prior)
    bank = [*estimates, *mixed]
    different = distinct_views(bank, raw)
    kept = list(detected['ids'])
    for j in info['ids']:
        if detect(mixed[j]) >= .32 and all(different(k, j+3) for k in kept):
            kept.append(j+3)
    return bank, dict(ids=prune(bank, kept), mixed=info)


def infer_with_prior(frame, matrix, nets, detect, generate):
    raw = supported_crop(frame, matrix)[0]
    estimates, record = infer(frame, matrix, nets, detect)
    return cross_select(raw, estimates, generate(raw), record, detect)