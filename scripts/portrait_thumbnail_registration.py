"""Register aligned gallery portraits to the visible shape of a single thumbnail."""

from itertools import product

import cv2
import numpy as np


def similarity_affine(side, transform):
    """Return a source-to-output affine matrix, with shifts in 16px grid units."""
    x, y, angle, scale = transform
    center = (side - 1) / 2.
    affine = cv2.getRotationMatrix2D((center, center), float(angle), float(scale))
    affine[:, 2] += np.array([x, y]) * (side/16.)
    return affine


def warp_thumbnails(thumbnails, transform):
    """Apply the same similarity transform to a bank of gray thumbnails."""
    height, width = thumbnails.shape[1:]
    if height != width:
        raise ValueError("Expected square thumbnails")
    affine = cv2.invertAffineTransform(similarity_affine(width, transform))
    yy, xx = np.mgrid[:height, :width].astype(np.float32)
    x = affine[0, 0]*xx+affine[0, 1]*yy+affine[0, 2]
    y = affine[1, 0]*xx+affine[1, 1]*yy+affine[1, 2]
    return _sample_bilinear(thumbnails, x, y)


def _sample_bilinear(images, x, y):
    height, width = images.shape[-2:]
    x, y = np.clip(x, 0., width-1), np.clip(y, 0., height-1)
    ix, iy = x.astype(np.int32), y.astype(np.int32)
    fx, fy = (x-ix).astype(np.float32), (y-iy).astype(np.float32)
    ax, ay = np.minimum(ix+1, width-1), np.minimum(iy+1, height-1)
    top = images[..., iy, ix]*(1-fx) + images[..., iy, ax]*fx
    bottom = images[..., ay, ix]*(1-fx) + images[..., ay, ax]*fx
    return top*(1-fy) + bottom*fy


def _unit(samples):
    flat = samples.reshape(len(samples), -1)
    return flat/np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-5)


def shape_descriptors(thumbnails, weights):
    """Give contrast-independent descriptors for whole shape and signed edges."""
    weights = np.asarray(weights, dtype=np.float32)
    total = float(weights.sum())
    values = np.asarray(thumbnails, dtype=np.float32)
    if (values.ndim != 3 or not values.size or weights.shape != values.shape[1:]
            or not np.isfinite(total) or total <= 0 or weights.min() < 0):
        raise ValueError("Expected a bank of matching thumbnails and spatial weights")
    mean = (values * weights).sum(axis=(1, 2), keepdims=True) / total
    tones = _unit((values-mean)*np.sqrt(weights))
    dx = np.diff(values,axis=2) * np.sqrt(.5*(weights[:, 1:]+weights[:, :-1]))
    dy = np.diff(values,axis=1) * np.sqrt(.5*(weights[1:]+weights[:-1]))
    gradient = _unit(np.concatenate((dx.reshape(len(values), -1), dy.reshape(len(values), -1)), axis=1))
    return np.concatenate((np.sqrt(.28)*tones, np.sqrt(.72)*gradient), axis=1).astype(np.float32)


def portrait_observation_descriptors(thumbnails, weights):
    """Describe visible structure and reliable chromaticity on a BGR sensor grid."""
    values = np.asarray(thumbnails, dtype=np.float32)
    if (values.ndim != 4 or values.shape[-1] != 3 or not values.size
            or not np.isfinite(values).all() or values.min() < 0 or values.max() > 255):
        raise ValueError("Expected a batch of finite BGR sensor thumbnails in [0, 255]")
    luminance = values @ np.array([.114, .587, .299], dtype=np.float32)
    structure = shape_descriptors(luminance, weights)
    reliability = ((values > 4) & (values < 251)).mean(axis=-1).astype(np.float32)
    differences = values[..., (0, 2)] - values[..., 1:2]
    chroma = differences / np.maximum(values.sum(axis=-1, keepdims=True), 1.e-4)
    support = np.sqrt(np.asarray(weights, dtype=np.float32))
    chroma = _unit(chroma * (reliability * support)[..., None])
    reliable_pattern = _unit(reliability * support)
    return np.concatenate((structure, .4*chroma, .25*reliable_pattern), axis=1)



def photometric_duplicate_scores(reference, gallery, *, batch_size=256):
    """Score aligned grayscale thumbnails in both orientations.

    Signed gradients and normalized luminance make the scores invariant to
    positive exposure and black-level changes within the unsaturated range.
    The two columns are original and reflected scores. Determine a threshold
    on paired data from the same gallery before treating a score as a duplicate.
    """
    reference = np.asarray(reference, dtype=np.float32)
    gallery = np.asarray(gallery)
    if (reference.ndim != 2 or min(reference.shape) < 2 or gallery.ndim != 3
            or gallery.shape[1:] != reference.shape or not np.isfinite(reference).all()
            or not isinstance(batch_size, (int, np.integer)) or isinstance(batch_size, (bool, np.bool_))
            or batch_size < 1):
        raise ValueError("Expected matching grayscale thumbnails of at least two pixels per edge")
    weights = np.ones(reference.shape, dtype=np.float32)
    anchor = shape_descriptors(reference[None], weights)[0]
    scores = np.empty((len(gallery), 2), dtype=np.float32)
    for i in range(0, len(gallery), batch_size):
        batch = gallery[i:i+batch_size].astype(np.float32, copy=False)
        if not np.isfinite(batch).all():
            raise ValueError("Expected finite grayscale thumbnails")
        end = i+len(batch)
        scores[i:end, 0] = shape_descriptors(batch, weights)@anchor
        scores[i:end, 1] = shape_descriptors(batch[..., ::-1], weights)@anchor
    return scores


def _transform_penalty(v):
    x,y,angle,scale = v
    return .008*(x*x+y*y) + .00015*angle*angle + .45*(scale-1)**2


def coarse_gallery_registration(observation, thumbnails, weights):
    """Screen all gallery thumbnails under a fixed bank of similarity transforms."""
    gallery = np.asarray(thumbnails, np.float32)
    anchor = shape_descriptors(np.asarray(observation)[None],weights)[0]
    best = np.full(len(gallery), -np.inf, dtype=np.float32)
    transforms = np.zeros((len(gallery),4), np.float32)
    for v in product((0., -1.5, 1.5), (0., -1.5, 1.5), (0., -8., 8.), (1., .88, 1.12)):
        warped = warp_thumbnails(gallery,v)
        cost = shape_descriptors(warped,weights) @ anchor - _transform_penalty(v)
        kept = cost > best
        best[kept] = cost[kept]
        transforms[kept] = v
    return best, transforms


def refine_similarity(observation, thumbnail, weights, start):
    """Refine a coarse match without generating unrestricted geometric distortions."""
    query = shape_descriptors(np.asarray(observation)[None],weights)[0]
    image = np.asarray(thumbnail, np.float32)[None]
    lower = np.array([-2.75, -2.75, -14., .78])
    upper = np.array([2.75, 2.75, 14., 1.26])
    current = np.clip(np.asarray(start, np.float64),lower,upper)

    def evaluate(v):
        return float(shape_descriptors(warp_thumbnails(image,v),weights)[0] @ query - _transform_penalty(v))

    fitness = evaluate(current)
    for width in (1., .65, .38, .20):
        steps = np.diag(np.array([.8, .8, 5., .075]) * width)
        neighbors = np.clip(current+np.vstack((steps,-steps)),lower,upper)
        for point in neighbors:
            value = evaluate(point)
            if value > fitness:
                fitness, current = value, point
    return current, fitness


def local_translation(observation, thumbnail, weights):
    """Find a bounded local translation in pixels of the observation raster."""
    query = shape_descriptors(np.asarray(observation)[None], weights)[0]
    source = np.asarray(thumbnail, np.float32)[None]
    factor = 16. / source.shape[1]

    def score(p):
        moved = warp_thumbnails(source, (factor*p[0], factor*p[1], 0., 1.))
        return float(shape_descriptors(moved, weights)[0] @ query - .025*np.dot(p, p))

    neutral = score((0., 0.))
    best, point = neutral, np.zeros(2)
    for step in (1., .5, .25):
        vicinity = np.clip(point+np.array(list(product((0., -step, step), repeat=2))), -1.25, 1.25)
        for p in vicinity:
            rating = score(p)
            if rating > best:
                best, point = rating, p
    return (point if best > neutral+.025 else np.zeros(2)), best-neutral


def local_translation_hypotheses(observation, thumbnail, weights, anchors):
    """Find a supported shift and a separated near-equivalent alternative."""
    query = np.asarray(observation, np.float32)
    image = np.asarray(thumbnail, np.float32)
    anchors = np.asarray(anchors, np.float32)
    if (query.ndim != 2 or query.shape != image.shape or min(query.shape) < 2
            or anchors.ndim != 2 or anchors.shape[1] != 2 or not len(anchors)
            or not np.isfinite(query).all() or not np.isfinite(image).all()
            or not np.isfinite(anchors).all() or np.abs(anchors).max() > .75):
        raise ValueError("Expected matching gray thumbnails and bounded xy anchors")
    grid = np.array(list(product(np.linspace(-.75, .75, 9), repeat=2)), np.float32)
    offsets = np.vstack((grid, anchors))
    height, width = image.shape
    yy, xx = np.mgrid[:height, :width].astype(np.float32)
    candidates = _sample_bilinear(image, xx-offsets[:, 0, None, None], yy-offsets[:, 1, None, None])

    signature = shape_descriptors(query[None], weights)[0]
    agreement = shape_descriptors(candidates, weights) @ signature
    prior = np.square(offsets[:, None]-anchors).sum(axis=-1).min(axis=1)
    scores = agreement - .065*prior - .035*np.square(offsets).sum(axis=1)
    first = int(np.argmax(scores))
    separated = np.linalg.norm(offsets-offsets[first], axis=1) >= .25
    near = np.flatnonzero(separated & (scores >= scores[first]-.045))
    second = first
    if len(near):
        preference = np.linalg.norm(offsets[near]-anchors[-1], axis=1) - .15*scores[near]
        second = int(near[np.argmin(preference)])
    return offsets[first], offsets[second], float(scores[first]-scores[second])


def warp_local(image, region_masks, offsets):
    """Apply a smooth, bounded translation field blended from individual local shifts."""
    image = np.asarray(image)
    masks = np.asarray(region_masks, dtype=np.float32)
    offsets = np.asarray(offsets, dtype=np.float32)
    if (image.ndim not in (2, 3) or min(image.shape[:2]) < 2
            or masks.ndim != 3 or masks.shape[1:] != image.shape[:2] or not masks.size
            or offsets.shape != (len(masks), 2) or not np.isfinite(offsets).all()
            or not np.isfinite(masks).all() or masks.min() < 0 or masks.max() > 1):
        raise ValueError("Expected an image, one spatial mask and one finite xy shift per region")
    displacement = (masks.transpose(1, 2, 0) @ offsets) / np.maximum(1., masks.sum(axis=0))[..., None]
    dy, dx = np.gradient(displacement, axis=(0, 1))
    slope = np.sqrt(np.square(dx).sum(axis=2)+np.square(dy).sum(axis=2)).max()
    displacement *= min(1., .70/max(.000001, float(slope)))
    y, x = np.mgrid[:image.shape[0], :image.shape[1]].astype(np.float32)
    return cv2.remap(image, x-displacement[..., 0], y-displacement[..., 1],
                     cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
