"""Recover local contrast using agreement across scales in a paired face estimate."""
import cv2
import numpy as np


def smooth(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


def render(raw, prior, restored):
    """Return three variants for a single observed BGR crop and its two estimates."""
    for x in (raw, prior, restored):
        if x.shape != (512, 512, 3) or x.dtype != np.uint8:
            raise ValueError("expected aligned 512px BGR8 inputs")
    base = prior.astype('f')
    delta = restored.astype('f') - base
    mid = base + .55 * (smooth(delta, 1.6) - smooth(delta, 4)) + .6 * smooth(raw - base, 20)
    # Estimate a local gain from the in-phase part of the restored luminance.
    # Never paste the full high-frequency residual into the face.
    def lum(x):
        return cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype('f')

    x, y = lum(prior), lum(restored)
    gain_only = mid.copy()
    supported = mid.copy()
    for sigma in (1., 2.5):
        xlow, ylow = smooth(x, sigma), smooth(y, sigma)
        a, b = x - xlow, y - ylow
        aa, ab, bb = [smooth(t, 4.) for t in (a*a, a*b, b*b)]
        gain = np.clip((ab - aa) / (aa + .5), 0., .65)
        confidence = np.clip(ab / np.sqrt((aa+.25)*(bb+.25)), 0., 1.)
        change = a * gain
        gain_only += change[..., None]
        # Keep new detail weak where the two estimates disagree in phase.
        residual = b - a * (ab / (aa+.25))
        limit = .5 * np.sqrt(aa + .25)
        blend = confidence * np.clip(residual, -limit, limit)
        supported += (change + blend)[..., None]
        x, y = xlow, ylow
    return np.clip(np.rint([mid, gain_only, supported]), 0, 255).astype(np.uint8)


def normalize(raw, prior, restored):
    """Match coarse lighting without pasting periodic capture noise into the face."""
    for x in (raw, prior, restored):
        if x.shape != (512, 512, 3) or x.dtype != np.uint8:
            raise ValueError("expected aligned 512px BGR8 inputs")
    face = restored.astype('f')
    base = prior.astype('f')
    illumination = .8 * smooth(raw - face, 18)
    toned = face + illumination
    # Compress only excess local high-frequency energy relative to the prior.
    def band(image, sigma):
        return image - smooth(image, sigma)

    def energy(x):
        y = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
        return np.sqrt(smooth(y*y, 6.) + .25)

    corrected = toned.copy()
    for sigma in (1., 2.5):
        x, y = band(base, sigma), band(face, sigma)
        weight = np.minimum(1., energy(x) / energy(y))[..., None]
        corrected += (weight - 1.) * y
        face, base = face-y, base-x
    # Keep face geometry in the coarse band while reusing prior fine edges.
    locked = .65 * prior.astype('f') + .35 * corrected
    locked += .65 * smooth(corrected - prior, 3.)
    return np.clip(np.rint([restored, toned, corrected, locked]), 0, 255).astype(np.uint8)


def mix(raw, pools, records):
    """Pick one qualified rendering per source before comparing distinct sources."""
    from itertools import combinations
    from portrait_aligned_novelty_1020 import distinct
    from portrait_exposure_replay_1038 import choose
    from portrait_retain_anchor import distinct_views

    if not pools or len(pools) != len(records):
        raise ValueError('expected paired image pools and reports')
    n = len(pools[0])
    if not 1 <= n <= 16 or any(len(x) != n or len(r['rows']) != n
                               for x, r in zip(pools, records)):
        raise ValueError('inconsistent source counts')
    images, selected, values = [], [], []
    for j in range(n):
        for branch, report in enumerate(records):
            row = report['rows'][j]
            if (row['clear'] and row['detector'] >= .32 and
                    min(row['eye'], row['train']) >= .55):
                images.append(pools[branch][j])
                selected.append([branch, j])
                values.append(row['eye'] + row['train'])
                break
    if not images:
        return []
    different = distinct_views(images, raw)
    links = [(a, b) for a, b in combinations(range(len(images)), 2)
             if different(a, b) and distinct(images[a], images[b])]
    return [selected[i] for i in choose(values, links)]


def interpolate(raw, prior, restored):
    """Trade off coarse outline and local texture independently of the colour cast."""
    balanced = normalize(raw, prior, restored)[2].astype('f')
    base = prior.astype('f')
    offset = .8 * smooth(raw - base, 18)
    delta = balanced - base - offset
    return np.clip(np.rint([base + offset + t * delta for t in (.2, .4, .6, .8)]),
                   0, 255).astype(np.uint8)