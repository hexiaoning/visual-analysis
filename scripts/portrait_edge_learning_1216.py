"""Single-image edge prediction from synthetic recapture pairs, CPU research code."""
import cv2
import numpy as np

from portrait_carrier_1203 import ROI, byte, smooth
from portrait_native_grid_1213 import suppress
from portrait_contour_fusion_1215 import luminance


def clean_view(pic, matrix):
    if matrix.shape != (2, 3) or not np.isfinite(matrix).all():
        raise ValueError('expected affine alignment')
    return cv2.warpAffine(suppress(pic), matrix, (512, 512),
                          flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)


def channels(view):
    """Luminance spectrum and local edge features, all from the input."""
    gray = luminance(view)
    b, g, r = np.median(view[ROI], axis=(0, 1))
    if r > 1.55*max(15., g):
        gray = 255.*(np.maximum(.6*gray+.4*view[..., 2].astype('f'), 0.)/200.)**.7
    low = smooth(gray, 14.)
    energy = np.sqrt(smooth((gray-low)**2, 8.)+25.)
    spectrum = cv2.dct(gray)
    f = np.arange(512, dtype='f')/1024.
    radial = np.sqrt(f[:, None]**2+f**2)
    features = []
    # Smooth overlapping frequency channels rather than a hard inverse.
    for center in np.arange(.015, .211, .015):
        kernel = np.exp(-.5*((radial-center)/.011)**2)
        band = cv2.idct(spectrum*kernel)
        band -= kernel[0, 0]*low
        features.extend((band, band*10./energy, band*np.minimum(2., abs(band)/6.)))
    for radius in (1.5, 3., 6.):
        v = smooth(gray, radius)
        dx, dy = (cv2.Sobel(v, -1, k, 1-k, scale=.125) for k in (1, 0))
        mag = dx*dx+dy*dy
        curve = (cv2.Sobel(dx, -1, 1, 0, scale=.125)*dx*dx
                 +cv2.Sobel(dy, -1, 0, 1, scale=.125)*dy*dy
                 +2*cv2.Sobel(dx, -1, 0, 1, scale=.125)*dx*dy)/(mag+1.)
        features.extend((curve, curve*mag/(mag+16.), curve*10./energy))
    return np.stack(features, -1)


def accumulate(view, ref, rng):
    """Sufficient statistics for one training pair, without retaining facial patches."""
    points = rng.choice(256*256, 12000, replace=False)
    x = channels(view)[ROI].reshape(65536, -1)[points].astype('d')
    y = luminance(ref)
    target = (y-smooth(y, 14.))[ROI].ravel()[points].astype('d')
    return x.T@x, x.T@target


def solve(gram, cross):
    if gram.shape != (51, 51) or cross.shape != (51,):
        raise ValueError('invalid training statistics')
    reg = np.diag(gram)*.0001+1.
    return np.linalg.solve(gram+np.diag(reg), cross).astype('f')


def predict(view, prior, weights):
    if weights.shape != (51,) or not np.isfinite(weights).all():
        raise ValueError('expected finite edge coefficients')
    y = luminance(prior)
    band = channels(view)@weights
    shift = np.clip(band-(y-smooth(y, 14.)), -64., 64.)
    # Compare direct edge reconstruction with a version retaining prior microtexture.
    return np.stack([byte(prior.astype('f')+delta[..., None])
                     for delta in (shift, smooth(shift, 1.4))])


def coherent(prior, prediction):
    """Transfer local shading only where signed edges agree across scales."""
    a, b = luminance(prior), luminance(prediction)
    weight = np.ones(a.shape, 'f')
    for s in (1.4, 4.):
        def grad(y):
            v = smooth(y, s)
            return np.stack([cv2.Sobel(v, -1, k, 1-k, scale=.125)
                             for k in (1, 0)], axis=-1)
        u, v = grad(a), grad(b)
        cross = smooth((u*v).sum(-1), 5.)
        total = smooth((u*u+v*v).sum(-1), 5.)
        weight = np.minimum(weight, np.clip((2*cross/(total+1.)-.45)/.45, 0., 1.))
    delta = smooth(b-a, 1.2)
    return byte(prior.astype('f')+(weight*np.clip(delta, -24., 24.))[..., None])


def splice(fused, prediction):
    """Preserve broad geometry and the finest details, updating midrange contrast."""
    change = luminance(prediction)-luminance(fused)
    mid = smooth(change, 1.)-smooth(change, 3.5)
    return byte(fused.astype('f')+np.clip(mid, -16., 16.)[..., None])


def broad(view, prior, radius):
    """Test a broad blur hypothesis while limiting amplification of local glare."""
    x, y = luminance(view), luminance(prior)
    if not 3. <= radius <= 12.:
        raise ValueError('expected a blur radius between 3 and 12 pixels')
    # Difference between a predicted camera view and the original, after
    # contrast matching. Keep the phase of fine detail supplied by the prior.
    z = smooth(y, radius)
    u = x-smooth(x, 24.)
    v = z-smooth(z, 24.)
    xx, yy = smooth(u*u, 20.), smooth(v*v, 20.)
    scale = np.clip(np.sqrt((yy+12.)/(xx+12.)), .55, 2.1)
    error = np.clip(u*scale-v, -32., 32.)
    f = np.arange(512, dtype='f')/1024.
    t = 2.*np.pi**2*radius**2*(f[:, None]**2+f**2)
    h = np.exp(-t)
    delta = cv2.idct(cv2.dct(error)*h/(h*h+.012+.002*t))
    support = np.clip(smooth(u*v, 20.)/np.sqrt((xx+9.)*(yy+9.)), 0., 1.)
    return byte(prior.astype('f')+(np.clip(delta, -36., 36.)*support)[..., None])