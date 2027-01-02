"""Block-compression-aware optical reconstruction from one decoded BGR crop."""
import cv2
import numpy as np
from portrait_radiometric_bank_1210 import fit, kernel, response, restore, polish, choose, recover


def block_signal(pic):
    """Estimate periodic changes in local contrast without reading file metadata."""
    if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
        raise ValueError('expected an aligned 512px BGR8 input')
    y = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')
    scores = []
    for a in (y, y.T):
        delta = np.minimum(np.abs(np.diff(a, axis=1)), 8.)
        phase = np.array([delta[:, j::8].mean() for j in range(8)])
        scores.append(float(np.ptp(phase)))
    return min(scores)


def regularized(pic, psf, gamma, gain):
    optical = restore(pic, psf, gamma, noise_gain=gain).astype('f')
    change = optical - pic
    gray = cv2.cvtColor(change, cv2.COLOR_BGR2GRAY)[..., None]
    # Chroma is usually more strongly subsampled than luminance.
    detail = gray + .45*cv2.GaussianBlur(change-gray, (0, 0), 2.)
    return np.clip(np.rint(pic+detail), 0, 255).astype('u1')


def reconstruct(pic):
    strength = block_signal(pic)
    if strength < .12:
        z, record = recover(pic)
        return z, dict(record, block=strength)
    params = fit(pic)
    if params is None or params[2] < .35:
        return None, dict(valid=False, fit=params, block=strength)
    psf = kernel(*params[:2])
    gamma = response(pic, psf)
    gain = 16. if params[1] is None else 10.
    z = regularized(pic, psf, gamma, gain)
    z = polish(pic, z, psf, gamma, 10)
    z = constrain(pic, z, psf, gamma)
    _, scores = choose(pic, [(z, gamma)], params)
    return z, dict(scores[0], fit=params, block=strength)


def constrain(pic, z, psf, gamma, rounds=6):
    """Minimum-energy local corrections in linear light for violated pixel intervals."""
    from scipy.sparse import csr_matrix
    from scipy.optimize import minimize
    from portrait_radiometric_bank_1210 import replay
    offsets = np.argwhere(psf > 0)
    weights = psf[tuple(offsets.T)].astype('d')
    linear = (z.astype('d')/255.)**gamma
    best, peak = z, 256.
    active = np.zeros(pic.shape, bool)
    out = z
    for step in range(rounds+1):
        err = np.abs(replay(out, psf, gamma).astype('f')-pic)
        if err.max() < peak:
            best, peak = out, float(err.max())
        if peak <= 4. or step == rounds:
            break
        active |= err > (4 if step == 0 else 3)
        if active.sum() > 16000:
            break
        v, u, c = np.where(active)
        rows = 511 - np.abs(np.abs(v[:, None]+offsets[:, 0]-16)-511)
        cols = 511 - np.abs(np.abs(u[:, None]+offsets[:, 1]-16)-511)
        ids, inverse = np.unique(((rows*512+cols)*3+c[:, None]).ravel(), return_inverse=True)
        mat = csr_matrix((np.tile(weights, len(v)), inverse,
                          np.arange(len(v)+1)*len(weights)), shape=(len(v), len(ids)))
        center = pic[active].astype('d')
        low = (np.maximum(center-3.75, 0)/255.)**gamma
        high = (np.minimum(center+3.75, 255)/255.)**gamma
        x0 = linear.ravel()[ids]
        scale = 1./np.sqrt(np.square(weights).sum())

        def objective(a):
            force = a[0]-a[1]
            shift = scale*(mat.T @ force)
            x = np.clip(x0+shift, 0., 1.)
            residual = np.stack([mat@x-low, high-mat@x])
            return scale*np.sum(a*residual)-.5*np.square(x-x0).sum(), scale*residual.ravel()

        result = minimize(lambda f: objective(f.reshape(2, -1)), np.zeros(2*len(v)),
                          method='L-BFGS-B', jac=True, bounds=[(0., None)]*(2*len(v)),
                          options=dict(maxiter=100, ftol=1.e-12, gtol=1.e-8))
        pos, neg = result.x.reshape(2, -1)
        solution = np.clip(x0+scale*(mat.T@(pos-neg)), 0., 1.)
        out = z.copy()
        out.ravel()[ids] = np.rint(255*solution**(1./gamma)).astype('u1')
    return best