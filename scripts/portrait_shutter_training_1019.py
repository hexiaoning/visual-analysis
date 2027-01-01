"""Reconstruct local endpoint differences without globally warping the prior."""
import cv2
import numpy as np

from portrait_camera_979 import screen_route
from portrait_texture_1018 import assemble, render, steering, texture


def residual_pair(center, predictions):
    """Choose sign-related contrasts around a common sharp center."""
    if (center.shape != (512, 512, 3) or center.dtype != np.uint8 or
            predictions.shape != (2, 512, 512) or not np.isfinite(predictions).all()):
        raise ValueError("Expected one BGR center and two finite luminance predictions")
    delta = .5*(predictions[1].astype('f')-predictions[0].astype('f'))
    # A broad lighting offset is not useful evidence of a different face.
    delta -= cv2.GaussianBlur(delta, (0, 0), 12.)
    strength = cv2.boxFilter(delta*delta, -1, (25, 25))
    y = cv2.cvtColor(center, cv2.COLOR_BGR2GRAY).astype('f')
    band = y-cv2.GaussianBlur(y, (0, 0), 6.)
    power = cv2.boxFilter(band*band, -1, (25, 25))
    # Cap local energy relative to the independently reconstructed texture.
    amplitude = np.minimum(1., np.sqrt((power+1.)/(strength+1.)))
    yy, xx = np.indices(y.shape, dtype='f')
    aperture = np.exp(-.5*(((xx-256.)/150.)**6+((yy-289.)/161.)**6))
    margin = np.minimum(center, 255-center).min(2)
    offset = np.rint(delta*aperture*amplitude)
    offset = np.clip(offset, -margin.astype('f'), margin)
    return [(center+sign*offset[..., None]).astype('uint8') for sign in (-1., 1.)]


def generate(raw, prior, motion_model, net, detect):
    clean, _, screen = screen_route(raw)
    if screen:
        return [prior], dict(corrected=False, ids=[0], screen=True)
    field, info = steering(clean, prior, motion_model)
    center = render(clean, prior, np.zeros_like(field), net)[0]
    alternatives = []
    if info['amplitude']:
        gray = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY).astype('f')
        predictions = texture(gray, field, net)
        alternatives = residual_pair(center, predictions)
    pics, record = assemble(clean, prior, center, alternatives, detect)
    return pics, dict(**record, **info)