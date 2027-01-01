"""Learn local phase alternatives from distinct videos using raw patches only."""
import cv2
import numpy as np


def gray(pic):
    if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
        raise ValueError("Expected 512px aligned BGR8")
    return cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')


def patches(x):
    return np.lib.stride_tricks.sliding_window_view(x, (16, 16))[128:432:8, 80:432:8].reshape(-1, 256)


def design(raw):
    # Include wider context at half resolution and normalize by local contrast.
    a = gray(raw)
    wider = cv2.resize(a, (256, 256), interpolation=cv2.INTER_AREA)
    b = np.lib.stride_tricks.sliding_window_view(wider, (16, 16))[60:212:4, 36:212:4].reshape(-1, 256)
    x = patches(a)
    mid = x.mean(1, keepdims=True)
    scale = np.sqrt(x.var(1, keepdims=True)+36.)
    context = b.reshape(-1, 8, 2, 8, 2).mean((2, 4))
    return np.hstack([x-mid, context.reshape(-1, 64)-mid])/scale, mid, scale


def training(raw, refs):
    if len(refs) != 4:
        raise ValueError("Expected four training observations")
    x, mid, scale = design(raw)
    targets = np.stack([(patches(gray(t))-mid)/scale for t in refs], axis=1)
    center = targets.mean(1)
    shape = center.reshape(-1, 16, 16)
    banks = [center]
    # Sort within the exposure by the projection on horizontal and vertical
    # derivatives of the latent patch. Sign is consistent across nearby edges.
    for dim in (2, 1):
        derivative = np.gradient(shape, axis=dim).reshape(-1, 256)
        score = ((targets-center[:, None])*derivative[:, None]).mean(2)
        order = np.argsort(score, axis=1)
        ranked = np.take_along_axis(targets, order[:, :, None], axis=1)
        banks.extend([ranked[:, 0], ranked[:, -1]])
    y = np.hstack(banks)
    return x.T@x, x.T@y, len(x)


def fit(stats, held_out):
    rows = [v for video, v in stats if video != held_out]
    if not rows:
        raise ValueError("No independent training videos")
    xx, xy, n = map(sum, zip(*rows))
    return np.linalg.solve(xx.astype(float)+np.eye(len(xx))*(.002*n), xy).astype('f')


def compose(values):
    window = np.outer(np.hanning(18)[1:-1], np.hanning(18)[1:-1]).astype('f')
    y = np.zeros((512, 512), 'f')
    w = np.zeros_like(y)
    blocks = values.reshape(38, 44, 16, 16)*window
    for i in range(16):
        for j in range(16):
            sl = np.s_[128+i:432+i:8, 80+j:432+j:8]
            y[sl] += blocks[:, :, i, j]
            w[sl] += window[i, j]
    return y/np.maximum(w, 1.e-6)


def propose(raw, prior, model):
    x, mid, scale = design(raw)
    if model.shape != (320, 1280) or not np.isfinite(model).all():
        raise ValueError("Unexpected profile model")
    values = (x@model)*scale+mid
    anchor = gray(prior)
    y, u = np.indices(anchor.shape, dtype='f')
    mask = np.clip(np.minimum.reduce([u-96., 416.-u, y-144., 416.-y])/40., 0., 1.)
    def render(z):
        delta = compose(z)-anchor
        # Preserve broad shading and the finest detail of the image prior.
        change = cv2.GaussianBlur(delta, (0, 0), 1.)-cv2.GaussianBlur(delta, (0, 0), 9.)
        return np.clip(np.rint(prior.astype('f')+(mask*np.clip(change, -48., 48.))[..., None]),
                       0, 255).astype('uint8')
    return [prior, *[render(t) for t in np.split(values, 5, axis=1)]]

def relative_modes(prior, predicted):
    """Transfer only differential phase from the learned modes to the sharp prior."""
    if len(predicted) != 6:
        raise ValueError('Expected prior, center and four modes')
    center = gray(predicted[1])
    y = gray(prior)
    def energy(a):
        z = cv2.GaussianBlur(a, (0, 0), 1.)-cv2.GaussianBlur(a, (0, 0), 5.)
        return cv2.boxFilter(z*z, -1, (25, 25))
    gain = np.clip(np.sqrt((energy(y)+9.)/(energy(center)+9.)), .5, 1.6)
    out = [prior]
    for a, b in ((2, 3), (4, 5)):
        change = gain*.5*(gray(predicted[a])-gray(predicted[b]))
        for sign in (1., -1.):
            out.append(np.clip(np.rint(prior.astype('f')+sign*change[..., None]),
                               0, 255).astype('uint8'))
    return out