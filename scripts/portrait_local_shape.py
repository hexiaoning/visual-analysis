"""Small, smooth alternatives to an aligned face prior for offline evaluation."""
import cv2
import numpy as np


def _axis(gray, cx, cy, width):
    # Fit the center of a dark line independently in vertical strips, with
    # weak pull toward the alignment template when there is no clear ridge.
    rows = np.arange(cy-23, cy+24)
    patch = gray[cy-23:cy+24, cx-width:cx+width+1]
    dark = np.maximum(0., cv2.GaussianBlur(patch, (0, 0), 6.) - patch)
    weight = dark * np.exp(-.5*((rows-cy)/12.)**2)[:, None]
    offsets = (rows-cy) @ weight / (20. + weight.sum(axis=0))
    offsets = cv2.GaussianBlur(offsets[None, :], (0, 0), 6.)[0]
    return cy + np.interp(np.arange(512), np.arange(cx-width, cx+width+1), offsets)


def displacements(prior):
    """Inverse displacement fields for aperture and width hypotheses."""
    if prior.shape != (512, 512, 3) or prior.dtype != np.uint8:
        raise ValueError("Expected 512px BGR8 face")
    gray = cv2.cvtColor(prior, cv2.COLOR_BGR2GRAY).astype(np.float32)
    y, x = np.indices(gray.shape, dtype=np.float32)
    dy = np.zeros_like(y)
    for cx, cy, width in ((195, 238, 42), (317, 238, 42), (256, 368, 66)):
        v = y - _axis(gray, cx, cy, width)
        area = np.exp(-.5*(((x-cx)/width)**2+(v/24.)**2))
        dy += 5.*np.tanh(v/9.)*area
    # The two sides move oppositely, with an independent nose-width term.
    t = x - 256.
    face = np.exp(-.5*((t/137.)**4+((y-315.)/100.)**4))
    nose = np.exp(-.5*((t/43.)**2+((y-310.)/33.)**2))
    dx = (5.*np.tanh(t/65.)*face + 3.*np.tanh(t/15.)*nose).astype(np.float32)
    return dx, dy


def alternatives(prior):
    dx, dy = displacements(prior)
    y, x = np.indices(dx.shape, dtype=np.float32)
    for horizontal, vertical in ((1, 1), (-1, -1), (1, -1), (-1, 1)):
        yield cv2.remap(prior, x+horizontal*dx, y+vertical*dy,
                        cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)