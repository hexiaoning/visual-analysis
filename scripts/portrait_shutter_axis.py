"""Learn an undirected shutter axis from radial bands of log spectral power."""
import numpy as np


def harmonics(gray):
    image = np.asarray(gray, dtype=np.float64)
    if (image.ndim != 2 or min(image.shape) < 128 or image.shape[0] != image.shape[1]
            or not np.isfinite(image).all()):
        raise ValueError("Expected a finite square luminance map")
    n = image.shape[0]
    c = np.arange(n)-(n-1)*.5
    r = np.hypot(c[:, None], c[None, :])/(n*.48)
    window = np.maximum(0., 1.-r*r)**2
    spectrum = np.fft.fft2(window*(image-(image*window).sum()/window.sum()))
    power = np.log1p(np.abs(spectrum)**2/window.sum())
    f = np.fft.fftfreq(n)
    z = f[None, :]+1j*f[:, None]
    rho = np.abs(z)
    second = (z/np.maximum(rho, 1.e-8))**2
    bands = np.geomspace(.018, .45, 17)
    rows = []
    for a, b in zip(bands, bands[1:]):
        mask = (rho >= a) & (rho < b)
        rows.append((second[mask]*power[mask]).mean() if mask.any() else 0j)
    return np.array(rows)


def train(features, displacements, ridge=.5):
    """Share coefficients across both quadratures to preserve rotation symmetry."""
    f = np.asarray(features)
    d = np.asarray(displacements, dtype=float)
    if (f.ndim != 2 or f.shape[1] != 16 or d.shape != (len(f), 2)
            or not np.isfinite(f).all() or not np.isfinite(d).all()
            or not len(f) or ridge <= 0 or not np.isfinite(ridge)):
        raise ValueError("Invalid feature matrix, displacements or penalty")
    z = d[:, 0]+1j*d[:, 1]
    target = (z/np.maximum(2., abs(z)))**2
    x = np.vstack((f.real, f.imag))
    y = np.concatenate((target.real, target.imag))
    return np.linalg.solve(x.T@x+ridge*np.eye(16), x.T@y)


def components(gray, weights):
    axis = harmonics(gray)@np.asarray(weights)
    theta = .5*np.angle(axis)
    return np.array([np.cos(theta), np.sin(theta)])


def steer(horizontal, vertical, direction):
    """Even modes interpolate by energy, odd modes by signed projection."""
    x, y = np.asarray(horizontal, dtype='f'), np.asarray(vertical, dtype='f')
    u, v = direction
    if (x.shape != y.shape or x.ndim != 3 or x.shape[0] != 5
            or not np.isclose(u*u+v*v, 1.)):
        raise ValueError("Expected two anchor-plus-four stacks and a unit direction")
    even = u*u*x+v*v*y
    odd = u*x+v*y
    even[1:] = .5*((even[1:]+even[:0:-1])+(odd[1:]-odd[:0:-1]))
    return even
