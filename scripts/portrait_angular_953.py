"""Fit exposure rotation and zoom from the spread of local edge normals."""
import cv2
import numpy as np

from portrait_direction_952 import estimate


def fit_motion(design, variance, start):
    """Recover a rank-one motion covariance by robust Gauss-Newton iterations."""
    if (design.ndim != 2 or design.shape[1] != 4 or variance.shape != (len(design),)
            or start.shape != (4,) or not all(np.isfinite(q).all()
                                              for q in (design, variance, start))):
        raise ValueError("Invalid motion constraints")
    if len(design) < 32:
        return np.zeros(4)
    v = start.astype(float)
    for _ in range(15):
        normal = design@v
        error = normal**2-variance
        weight = 1./np.sqrt(4.+error**2)
        jac = (2.*normal[:, None])*design
        lhs = jac.T@(jac*weight[:, None])
        rhs = jac.T@(error*weight)
        ridge = len(error)*np.diag([.001, .001, .014, .014])
        update = np.linalg.solve(lhs+ridge, rhs+ridge@v)
        v -= .65*update
    return v


def estimate_motion(source):
    if source.dtype != np.uint8 or source.shape != (512, 512, 3):
        raise ValueError("Expected aligned BGR bytes")
    y = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY).astype('f')
    eig, vec = np.linalg.eigh(estimate(y))
    start = np.r_[vec[:, 1]*np.sqrt(max(.3, eig[1]-eig[0])), 0., 0.]

    def grad(sigma):
        q = cv2.GaussianBlur(y, (0, 0), sigma)
        return np.stack([cv2.Sobel(q, -1, i, 1-i, scale=.125) for i in (1, 0)], 2)

    a, b = grad(1.), grad(5.)
    u, v = np.linalg.norm(a, axis=2), np.linalg.norm(b, axis=2)
    active = ((v > 1.25) & (u >= .98*cv2.dilate(u, np.ones((3, 3), np.uint8)))
              & (np.sum(a*b, 2) > .95*u*v))
    j, i = np.nonzero(active[116:450, 80:432])
    j, i = j+116, i+80
    x, y = (i-256.)/128., (j-288.)/128.
    nx, ny = (b[j, i]/v[j, i, None]).T
    design = np.column_stack((nx, ny, x*ny-y*nx, x*nx+y*ny))
    ratio = (u[j, i]/v[j, i])**2
    var = np.clip(24./np.maximum(.3, ratio-1.)-1.-min(3., eig[0]), 0., 49.)
    return fit_motion(design, var, start)


def _midpoint(source):
    motion = estimate_motion(source)
    y, x = np.mgrid[:512, :512].astype('f')
    grid = np.stack([x, y], -1)
    u, v = (x-256.)/128., (y-288.)/128.
    omega, zoom = map(float, motion[2:])
    delta = np.stack([zoom*u-omega*v, zoom*v+omega*u], -1)
    full = delta+motion[:2].astype('f')

    def shift(pic, offset):
        return cv2.remap(pic, grid+offset, None, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT_101)

    def exposure(pic):
        return sum(shift(pic, t*full) for t in (-1.5, -1., -.5, 0., .5, 1., 1.5))/7.

    raw = source.astype('f')
    center = raw.copy()
    for _ in range(4):
        error = raw-exposure(center)
        center = np.clip(center+.8*exposure(error), 0., 255.)
    replay = exposure(center)
    rms = np.sqrt(np.mean((replay[160:424, 112:400]-raw[160:424, 112:400])**2))
    return center, motion, float(rms), grid, delta


def restore_midpoint(source):
    """Return the deconvolved midpoint without extra sharpening or time sampling."""
    center, motion, error, _, _ = _midpoint(source)
    return np.rint(center).clip(0, 255).astype(np.uint8), motion, error


def generate(source):
    """Synthesize temporal phases with global translation removed for aligned crops."""
    center, motion, rms, grid, delta = _midpoint(source)

    def byte(pic):
        return np.rint(pic).clip(0, 255).astype(np.uint8)

    sharp = center+.65*(center-cv2.GaussianBlur(center, (0, 0), 1.2))
    pics = [source, byte(center), byte(sharp)]
    for phase in (-1.5, -.5, .5, 1.5):
        pics.append(byte(cv2.remap(sharp, grid+phase*delta, None, cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REFLECT_101)))
    return np.stack(pics), motion, float(rms)
