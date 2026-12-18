"""Condition a smooth displacement field on one blurred portrait, before projection."""
import cv2
import numpy as np

from portrait_preimage import BlockMeanCamera
from portrait_shutter_detail import different


def _kernel(n, radius):
    dx = np.arange(n, dtype=np.float64)
    return np.exp(-.5*((dx[:, None]-dx)/radius)**2)


def _solve(matvec, diagonal, residual, rounds=60):
    """Preconditioned conjugate gradient for a positive observation covariance."""
    x = np.zeros_like(residual)
    r = residual.copy()
    p = r/diagonal
    energy = np.sum(r*p)
    target = max(1.e-15, energy*1.e-12)
    for _ in range(rounds):
        if energy <= target:
            break
        ap = matvec(p)
        step = energy/np.sum(p*ap)
        x += step*p
        r -= step*ap
        q = r/diagonal
        new = np.sum(r*q)
        p = q+(new/energy)*p
        energy = new
    return x


def _condition(residual, gradients, seed, sigma=4.):
    # Latent fields are horizontal shift, vertical shift, and local exposure.
    # Elementwise multiplication is the linearized observation operator.
    n = len(residual)
    jac = np.stack([gradients[0]*3.6, gradients[1]*3.6, np.full_like(residual, 6.)])
    kernels = np.stack([_kernel(n, radius) for radius in (1.42, 1.42, 2.6)])

    def cov(field):
        return kernels @ field @ kernels

    def observe(field):
        return np.sum(jac*field, axis=0)

    def system(z):
        return observe(cov(jac*z))+sigma**2*z

    diagonal = (jac**2).sum(axis=0)+sigma**2

    def back(z):
        return cov(jac*_solve(system, diagonal, z))

    mean = back(residual)
    if seed is None:
        return mean, None
    rng = np.random.default_rng(seed)
    root = np.linalg.cholesky(kernels+np.eye(n)*1.e-11)
    prior = root @ rng.normal(size=jac.shape) @ root.transpose(0, 2, 1)
    innovation = prior-back(observe(prior)+sigma*rng.normal(size=residual.shape))
    return mean, innovation


def _check(raw, draft):
    for p, n in [(raw, 32), (draft, 512)]:
        if not isinstance(p, np.ndarray) or p.shape != (n, n, 3) or p.dtype != np.uint8:
            raise ValueError(f'Expected {n}px BGR8 image')


def fields(raw, draft, seed=None):
    """Return mean and optionally two opposite conditional samples in pixel units."""
    _check(raw, draft)
    if seed is not None and (not isinstance(seed, (int, np.integer)) or seed < 0):
        raise ValueError('Expected a non-negative integer seed')

    def pool(p):
        return cv2.resize(p, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float64)

    y = cv2.cvtColor(draft.astype('f'), cv2.COLOR_BGR2GRAY)
    delta = cv2.cvtColor(raw.astype('f'), cv2.COLOR_BGR2GRAY)-pool(y)
    low = cv2.GaussianBlur(y, (0, 0), 1.6)
    jac = [pool(cv2.Sobel(low, -1, x, 1-x, scale=.125)) for x in (1, 0)]
    center, draw = _condition(delta, jac, seed)
    for state in ([center] if draw is None else [center, center+draw, center-draw]):
        flow = 3.6*state[:2].transpose(1, 2, 0)
        yield np.ascontiguousarray(flow, np.float32)


def _maps(flow):
    # Limit each component and its slope. The bilinear interpolant inherits
    # these bounds, so the inverse warp cannot fold back on itself.
    shift = 9.*np.tanh(flow/9.)
    slopes = [np.linalg.norm(np.diff(shift, axis=k), axis=2).max()/16. for k in (0, 1)]
    shift *= min(1., .72/max(1.e-6, np.linalg.norm(slopes)))
    grid = cv2.resize(shift, (512, 512), interpolation=cv2.INTER_LINEAR)
    axis = np.arange(512, dtype=np.float32)
    return axis+grid[..., 0], axis[:, None]+grid[..., 1]


def transport(draft, flow, *, opencl=False):
    if (not isinstance(flow, np.ndarray) or flow.shape != (32, 32, 2)
            or flow.dtype != np.float32 or not np.isfinite(flow).all()):
        raise ValueError('Expected finite 32px two-component field')
    x, y = _maps(flow)
    if opencl:
        draft, x, y = map(cv2.UMat, (draft, x, y))
    moved = cv2.remap(draft, x, y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    return moved.get() if opencl else moved


def refine(raw, draft, seed=None):
    """Always compare against the original observation, never the projected view."""
    camera = BlockMeanCamera(16)
    for j, field in enumerate(fields(raw, draft, seed)):
        pic = transport(draft, field)
        cost = float(np.sqrt(np.mean((camera.forward(pic).astype('f')-raw)**2)))
        result = camera.project_smooth(raw, pic)
        if not camera.contains(raw, result):
            raise ArithmeticError('Invalid camera replay')
        yield j, result, cost


def select(records):
    """Order primary means before samples. Reject near copies in both directions."""
    shown = []
    for name, pic, cost in records:
        if all(different(q, pic) and different(pic, q) for _, q, _ in shown):
            shown.append((name, pic, cost))
    return shown


def assemble(raw, drafts, baseline, costs, keep, seed=692):
    """Fit each retained draft independently and take two draws from the lead one."""
    from portrait_texture_alignment import descriptors

    if not (len(drafts) == len(baseline) == len(costs) == 3 and keep and keep[0] == 0):
        raise ValueError('Expected three decoder outputs and retained indices')
    means, samples = [], []
    for index in keep:
        ref = descriptors(baseline[index])[4].std()
        for j, pic, cost in refine(raw, drafts[index], seed if index == 0 else None):
            if cost > 1.1*costs[index] or not .85*ref <= descriptors(pic)[4].std() <= 1.2*ref:
                if j == 0:
                    means.append(((index, -1), baseline[index], costs[index]))
                continue
            (means if j == 0 else samples).append(((index, j), pic, cost))
    return means+samples


def predict(raw, velocity, detail, decode, seed=692):
    """Generate a set from just the 32px face and locally supplied model runners."""
    import portrait_haar_flow as haar

    if not isinstance(raw, np.ndarray) or raw.shape != (32, 32, 3) or raw.dtype != np.uint8:
        raise ValueError('Expected a 32px BGR8 area observation')
    camera = BlockMeanCamera(16)
    drafts = [decode(q) for q in haar._guides(raw, velocity, detail)]
    for p in drafts:
        _check(raw, p)
    costs = [float(np.sqrt(np.mean((camera.forward(p).astype('f')-raw)**2))) for p in drafts]
    base = [camera.project_smooth(raw, p) for p in drafts]
    return select(assemble(raw, drafts, base, costs, haar._accept(base, costs), seed))


def screen_field(observation, candidate, blur_scale):
    """Linearize displacement after fitting screen brightness and blur."""
    from portrait_glare_hypotheses import thumb, heldout, blur

    def pool(p):
        return cv2.resize(p, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float64)

    observed = thumb(observation)
    ref = thumb(candidate)
    projected = heldout(observed, blur(ref, blur_scale) if blur_scale else ref)
    jac = [pool(cv2.Sobel(projected, -1, x, 1-x, scale=1./64.)) for x in (1, 0)]
    center, _ = _condition(pool(observed-projected), jac, None)
    return np.ascontiguousarray(3.6*center[:2].transpose(1, 2, 0), np.float32)


def improves(before, after):
    from portrait_glare_hypotheses import plausible

    return (plausible(after) and after['low'] >= before['low']
            and after['mean'] > before['mean'] and after['error'] < before['error']
            and after['correlation'] >= before['correlation']
            and .95*before['detail'] <= after['detail'] <= 1.05*before['detail'])


def screen_refine(raw, records, infer):
    """Replace a view only on simultaneous improvement without losing distinctness."""
    import portrait_glare_hypotheses as glare
    from portrait_screen_hypotheses import _check

    _check(raw)
    obs = glare.degrid(raw)
    current = list(records)
    for j, (name, pic, _, _) in enumerate(current):
        before, _ = glare.score(obs, pic)
        flow = screen_field(obs, pic, before['scale'])
        moved = transport(pic, flow)
        after, replay = glare.score(obs, moved)
        if improves(before, after) and all(
                glare.distinct(p, moved, infer) for i, (_, p, _, _) in enumerate(current) if i != j):
            current[j] = (name, moved, after, replay)
    return current


def screen_predict(raw, velocity, detail, decode, infer):
    import portrait_local_paths as paths

    return screen_refine(raw, paths.screen_predict(raw, velocity, detail, decode, infer), infer)
