"""Learn local residual covariance from paired portraits for a single-image preview."""
import cv2
import numpy as np

import portrait_joint_heads as joint


# Overlap the three bands. Keep both eyes in one covariance model.
ZONES = ((48, 70, 28, 100), (65, 84, 45, 83), (79, 104, 37, 91))
CLUSTERS = 12
RANK = 12


def _roi(i):
    t, b, l, r = ZONES[i]
    return np.s_[t:b, l:r]


def _features(region):
    rows = np.stack([cv2.resize(pic, (16, 8), interpolation=cv2.INTER_AREA)
                     for pic in region]).reshape(len(region), -1)
    rows -= rows.mean(axis=1, keepdims=True)
    scale = np.sqrt(np.mean(rows**2, axis=1, keepdims=True)+100.)
    return rows/scale, scale


def _weights(features, centers):
    diff = np.mean((features[:, None, :]-centers[None, :, :])**2, axis=2)
    affinity = np.exp(-8.*(diff-diff.min(axis=1, keepdims=True)))
    return affinity/affinity.sum(axis=1, keepdims=True)


def fit(pairs):
    """Fit compressed conditional second moments. No reference lookup at inference."""
    if (pairs.dtype != np.uint8 or pairs.shape[1:] != (2, 128, 128)
            or len(pairs) < 4*CLUSTERS):
        raise ValueError("Expected training pairs of 128px grayscale previews and targets")
    out = {}
    for i in range(len(ZONES)):
        data = np.float32(pairs[(slice(None), slice(None), *_roi(i))])
        query, scale = _features(data[:, 0])
        delta = (data[:, 1]-data[:, 0]).reshape(len(data), -1)/scale
        centers = query[np.linspace(0, len(data)-1, CLUSTERS, dtype=int)]
        for _ in range(12):
            weight = _weights(query, centers)
            centers = weight.T@query/np.maximum(weight.sum(axis=0)[:, None], 1.e-6)
        out[f'centers{i}'] = centers
        factors = []
        for w in _weights(query, centers).T:
            mass = w/max(1.e-6, w.sum())
            residual = (delta-mass@delta)*np.sqrt(mass[:, None])
            # Rayleigh-Ritz on a small randomized subspace, no dense pixel covariance.
            seed = np.random.default_rng(171+i).standard_normal((delta.shape[1], 32), dtype=np.float32)
            for _ in range(4):
                seed, _ = np.linalg.qr(residual.T@(residual@seed))
            _, s, vt = np.linalg.svd(residual@seed, full_matrices=False)
            factors.append((s[:RANK, None]*vt[:RANK])@seed.T)
        out[f'factors{i}'] = np.stack(factors)
    return out


def load(path):
    with np.load(path, allow_pickle=False) as data:
        model = {}
        for i, (t, b, l, r) in enumerate(ZONES):
            for key, dims in ((f'centers{i}', (CLUSTERS, 128)),
                              (f'factors{i}', (CLUSTERS, RANK, (b-t)*(r-l)))):
                arr = data[key]
                if arr.shape != dims or arr.dtype != np.float32 or not np.isfinite(arr).all():
                    raise ValueError(f"Unexpected portrait statistics for {key}")
                model[key] = arr
        return model


def directions(preview, model):
    """Return two leading directions for each region in gray levels."""
    gray = np.float32(cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY))
    for i, (t, b, l, r) in enumerate(ZONES):
        crop = gray[_roi(i)]
        feature, scale = _features(crop[None])
        weights = _weights(feature, model[f'centers{i}'])[0]
        rows = model[f'factors{i}']*np.sqrt(weights[:, None, None])
        rows = rows.reshape(-1, crop.size)
        _, vectors = np.linalg.eigh(rows@rows.T)
        changes = vectors[:, -2:][:, ::-1].T@rows
        # Resolve the arbitrary eigenvector sign for a deterministic sample order.
        maximum = np.argmax(np.abs(changes), axis=1)
        changes *= np.sign(changes[np.arange(2), maximum])[:, None]
        yy, xx = np.mgrid[t:b, l:r]
        taper = np.minimum.reduce([yy-t, b-1-yy, xx-l, r-1-xx])/4.
        window = .5-.5*np.cos(np.pi*np.minimum(taper, 1.))
        yield changes.reshape(2, *crop.shape)*np.float32(window)*scale.item()


def drafts(raw, preview, model, strength=1.55):
    """Couple signs so each pair of zones sees all four sign combinations."""
    camera = joint.BlockMeanCamera(128//joint._side(raw))
    if preview.shape != (128, 128, 3) or preview.dtype != np.uint8 or not camera.contains(raw, preview):
        raise ValueError("Expected an observation-consistent 128px preview")
    if not np.isfinite(strength) or not 0. < strength <= 3.:
        raise ValueError("Expected finite positive spread up to three")
    modes = list(directions(preview, model))
    for signs in ((1, 1, 1), (-1, -1, 1), (-1, 1, -1), (1, -1, -1)):
        change = np.zeros((128, 128), np.float32)
        for i, (sign, mode) in enumerate(zip(signs, modes)):
            change[_roi(i)] += (sign*mode[0]+signs[(i+1) % 3]*mode[1])/np.sqrt(2.)
        delta = 68.*np.tanh(strength*change/68.)
        pic = np.uint8(np.clip(np.rint(preview+delta[..., None]), 0., 255.))
        # Only complete camera cells can be replaced without changing their
        # neighbors' sums. The bounds cover all three tapered patches and
        # are multiples of both supported block sizes (4 and 8).
        corrected = camera.project_smooth(raw, pic)
        result = preview.copy()
        result[48:104, 24:104] = corrected[48:104, 24:104]
        yield result


def render(raw, predict, model, restore):
    """Decode four coupled drafts and fit the same photographed block means."""
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    preview = next(joint.candidates(raw, predict))
    images, errors = [], []
    for draft in drafts(raw, preview, model):
        guess = restore(cv2.resize(draft, (512, 512), interpolation=cv2.INTER_CUBIC))
        delta = np.float32(camera.forward(guess))-raw
        errors.append(float(np.sqrt(np.mean(delta**2))))
        pic = camera.project_smooth(raw, guess)
        if not camera.contains(raw, pic):
            raise ArithmeticError("Candidate failed observation replay")
        images.append(pic)
    return images, errors


def extend(images, errors, fixed, landmarks=None):
    """Add only hypotheses distinct from the previous views and from each other."""
    import portrait_repeatable_motion as motion

    if (len(images) != 10 or len(errors) != 10 or not fixed or fixed[0] != 0
            or len(set(fixed)) != len(fixed) or not all(i in range(6) for i in fixed)
            or not all(np.isfinite(e) and e >= 0 for e in errors)):
        raise ValueError("Expected six existing proposals, four new ones and a center")
    eligible = [i for i in range(6, 10) if errors[i]**2 <= 2.*errors[0]**2]
    return (*fixed, *motion.extend(fixed, eligible, motion.signatures(images, landmarks), errors))
