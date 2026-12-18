"""Probe joint geometry not represented by an existing portrait collection."""
from pathlib import Path
import ctypes

import cv2
import numpy as np

import portrait_joint_envelopes as joint
import portrait_path_cover as path
from portrait_expression_sampler import graph
from portrait_shape_atlas import SCALES


class Support:
    def __init__(self, filename):
        if not Path(filename).is_absolute():
            raise ValueError('Absolute path required')
        self.library = ctypes.CDLL(str(Path(filename).resolve(strict=True)))
        self.run = self.library.exterior_support
        real = np.ctypeslib.ndpointer(np.float64, flags=('C_CONTIGUOUS', 'ALIGNED'))
        self.run.argtypes = [ctypes.c_int, real, ctypes.c_int, real, real, real]
        self.run.restype = ctypes.c_int

    def project(self, sites, goals):
        x, y = [np.require(t, np.float64, ['C', 'A']) for t in (sites, goals)]
        if (x.ndim != 2 or y.ndim != 2 or x.shape[1] != 6 or y.shape[1] != 6
                or not 1 <= len(x) <= 96 or not 1 <= len(y) <= 1024):
            raise ValueError('Expected bounded collections of six coordinates')
        w = np.empty((len(y), len(x)))
        bounds = np.empty((len(y), 3))
        if self.run(len(x), x, len(y), y, w, bounds):
            raise ValueError('Invalid coordinates')
        if (not np.isfinite(bounds).all() or not (w >= 0).all()
                or not np.allclose(w.sum(1), 1., atol=1.e-10, rtol=0.)):
            raise ArithmeticError('Invalid support projection')
        return w, bounds


def population(center, residuals):
    """Sample paired residual vectors intact, allowing for expression uncertainty."""
    ref = np.asarray(center, float)
    z = np.asarray(residuals, float)
    if (ref.shape != (6,) or z.ndim != 2 or z.shape[1] != 6 or not 12 <= len(z) <= 256
            or not np.isfinite(z).all() or not np.isfinite(ref).all()):
        raise ValueError('Expected one center and separate six-axis calibration samples')
    z = z/SCALES
    # Winsorize the length of a departure, retaining its direction.
    size = np.linalg.norm(z, axis=1)
    z = z*np.minimum(1., 2.75/np.maximum(size, 1.e-9))[:, None]
    bias = np.median(z, axis=0)
    e = z-bias
    proposals = ref+bias+np.vstack([e, -.8*e, .48*e])
    # The detector cannot distinguish a negative aperture from occlusion.
    proposals[:, [0, 4]] = np.maximum(proposals[:, [0, 4]], 0.)
    return proposals


def _loss(gaps):
    d = np.min(gaps, axis=1)
    return float(.55*np.mean(d)+.45*np.sqrt(np.mean(d*d)))


def select(states, goals, record, previous, start, limit=5):
    """Incremental coverage of whole residuals while keeping old views."""
    x = np.asarray(states, float)
    y = np.asarray(goals, float)
    eligible = np.asarray([r['eligible'] for r in record['diagnostics']])
    edges = np.asarray(record['edges'])
    ids = list(previous)
    if (x.ndim != 2 or y.ndim != 2 or x.shape[1] != 6 or y.shape[1] != 6 or not len(y)
            or not np.isfinite(x).all() or not np.isfinite(y).all() or eligible.dtype != bool
            or eligible.shape != (len(x),) or edges.shape != (len(x), len(x)) or edges.dtype != bool
            or not np.array_equal(edges, edges.T) or edges.diagonal().any()
            or type(limit) is not int or not 0 <= limit <= 16 or not ids
            or type(start) is not int or not 1 <= start <= len(x) or len(set(ids)) != len(ids)
            or any(type(j) is not int or not 0 <= j < start or not eligible[j] for j in ids)
            or any(not edges[j, i] for j in ids for i in ids if i != j)):
        raise ValueError('Inconsistent previous set or proposal graph')
    gaps = np.mean((y[:, None]-x)**2, axis=2)
    trace = [_loss(gaps[:, ids])]
    for _ in range(limit):
        options = [(_loss(gaps[:, ids+[j]]), j) for j in range(start, len(x))
                   if eligible[j] and edges[j, ids].all()]
        if not options:
            break
        loss, chosen = min(options)
        if loss >= trace[-1]-1.e-8:
            break
        ids.append(chosen)
        trace.append(loss)
    return ids, trace


def _plan(available, goals, history, support):
    """Choose a poorly covered residual, then move past its supporting plane."""
    w, bounds = support.project(available, goals)
    offset = goals-w@available
    nearest = np.linalg.norm(goals[:, None]-available, axis=2).min(1)
    # A large support deficit and sparse neighbors are different kinds of gap.
    # Use the certified lower bound even if the solver reached its step limit.
    priority = .70*np.minimum(bounds[:, 0], 1.8)+.30*np.minimum(nearest, 2.2)
    if history:
        nearest_trial = np.linalg.norm(goals[:, None]-goals[history], axis=2).min(1)
        priority *= np.minimum(1., nearest_trial/1.35)
    index = int(np.argmax(priority))
    if priority[index] < 1.e-6:
        return None
    v = offset[index]
    # Exceed the empirical target slightly to compensate for attenuation
    # by reprojection. Do not amplify a poorly resolved projection.
    target = goals[index].copy()
    if bounds[index, 0] > .03 and bounds[index, 1]-bounds[index, 0] < .005:
        target += v*min(.45, .55/np.linalg.norm(v))
    target[[0, 4]] = np.maximum(target[[0, 4]], 0.)
    return index, target, bounds[index].tolist()


def _control(states, target, jac, parents):
    # Keep the response of nose and brows independent from the tighter
    # eyelid and mouth limits. Never accumulate resampling across probes.
    limits = np.array([.32, .72, .74, .68, .48, .60])
    options = []
    for j in parents:
        delta = target-states[j]
        u = limits*joint.solve(jac*limits, delta)
        miss = jac@u-delta
        options.append((float(miss@miss+.12*(u@u)), j, u))
    _, j, u = min(options, key=lambda item: item[:2])
    return j, u


def limit_strain(grid, max_change=.23):
    """Limit the spectral norm of the displacement derivative in each cell.

    A bilinear displacement has a Jacobian affine in (x, y), so its maximum
    operator norm occurs at a corner. Horizontal and vertical derivatives
    may come from different edges of the same cell.
    """
    if (grid.shape != (320, 288, 2) or not np.isfinite(grid).all() or
            not 0 < max_change < 1.):
        raise ValueError('Invalid sampling map or strain budget')
    y, x = np.mgrid[112:432, 112:400]
    identity = np.stack((x, y), axis=2)
    displacement = grid-identity
    dx = np.diff(displacement, axis=1)
    dy = np.diff(displacement, axis=0)
    worst = 0.
    for a in (dx[:-1], dx[1:]):
        for b in (dy[:, :-1], dy[:, 1:]):
            # Square of the largest singular value of [a b].
            aa = a[..., 0]**2+a[..., 1]**2
            bb = b[..., 0]**2+b[..., 1]**2
            ab = a[..., 0]*b[..., 0]+a[..., 1]*b[..., 1]
            high = .5*(aa+bb+np.sqrt((aa-bb)**2+4.*ab**2))
            worst = max(worst, float(high.max())**.5)
    # Leave room for the float32 sampling grid conversion.
    gain = min(1., max(0., max_change-.0002)/max(worst, 1.e-12))
    return np.float32(identity+displacement*gain), gain, worst


def expand(raw, images, points, previous, start, jacobian, residuals,
           flow, infer, support, *, trials=12, stable=True):
    """Extend a measured path pool. start is its pre-probe length."""
    if (type(trials) is not int or not 0 <= trials <= 24 or type(start) is not int
            or not 11 <= start <= len(images) <= 64 or len(points) != len(images)
            or raw.shape != (32, 32, 3)
            or not all(joint.CAMERA.contains(raw, p) for p in images)):
        raise ValueError('Expected a single observation and its complete registered pool')
    original = np.asarray(jacobian, float)
    if original.shape != (6, 6) or not np.isfinite(original).all():
        raise ValueError('Expected a measured response matrix')
    pics, pts = list(images), list(points)
    n = len(pics)
    _, record = graph(pics, pts)
    states = path.geometry(pts)
    # The four registered views follow the four direct decodes before
    # consensus and detail. No unobserved landmark appears in this center.
    center = np.median(states[start-6:start-2], 0)
    goals = population(center, residuals)
    ids, _ = select(states, goals, record, previous, n, limit=0)
    valid = [j for j, row in enumerate(record['diagnostics']) if row['eligible']]
    parents = [j for j in valid if j < start and (not stable or j >= start-6)]
    if not parents:
        return pics, pts, dict(**record, prior=ids, ids=ids, loss=[_loss(
            np.mean((goals[:, None]-states[ids])**2, axis=2))], start=n,
            center=center.tolist(), steps=[], jac=original.tolist())
    history, controls, responses, steps = [], [], [], []
    jac = original
    for _ in range(trials):
        plan = _plan(states[valid], goals, history, support)
        if plan is None:
            break
        k, target, bounds = plan
        history.append(k)
        j, u = _control(states, target, jac, parents)
        for _ in range(7):
            grid, area = flow.grid(pts[j], u)
            if area >= .55:
                break
            u *= .80
        if area < .55 or np.linalg.norm(u) < .03:
            continue
        strain = {}
        if stable:
            grid, gain, maximum = limit_strain(grid)
            # The grid is contracted toward identity. Area here is a lower
            # bound for the contracted map, not the measured original one.
            strain = dict(gain=gain, original_norm=maximum, original_area=area)
            area = .77**2
            u = gain*u
        draft = pics[j].copy()
        draft[joint.ROI] = cv2.remap(pics[j], grid, None, cv2.INTER_CUBIC,
                                     borderMode=cv2.BORDER_REPLICATE)
        q = joint.project_face(raw, pics[j], draft)
        if not joint.CAMERA.contains(raw, q):
            raise ArithmeticError('Changed input thumbnail')
        mark = joint.locate(q, infer)
        try:
            measured = path.geometry([mark])[0]
            _, check = graph([pics[0], q], [pts[0], mark])
        except ValueError:
            continue
        accepted = check['diagnostics'][1]['eligible']
        if accepted:
            valid.append(len(pics))
            controls.append(u)
            responses.append(measured-states[j])
            # Refit the six controls with a ridge centered on the original
            # response. It is measured only on this face after projection.
            x, y = np.asarray(controls), np.asarray(responses)
            jac = np.linalg.solve(x.T@x+.75*np.eye(6), x.T@y+.75*original.T).T
        steps.append(dict(parent=j, index=k, goal=target.tolist(), interval=bounds,
                          measured=measured.tolist(), area=area, control=u.tolist(),
                          eligible=accepted, **strain))
        pics.append(q)
        pts.append(mark)
        states = np.vstack([states, measured])
    _, record = graph(pics, pts)
    selected, loss = select(states, goals, record, ids, n)
    return pics, pts, dict(**record, prior=ids, ids=selected, loss=loss, start=n,
                           center=center.tolist(), steps=steps, jac=jac.tolist())


def predict(raw, upsample, decode, fit, infer, cover, aperture, flow, residuals,
            optics, heads, sections, solver, support, calibration, *, stable=True, transfer=None,
            surface=None, refine_surface=False, contour_lock=None, exchange=False, elastic=None,
            quilt=None, rescue=None):
    import portrait_optical_layers as optical
    import portrait_section_views as views
    old, record = optical.predict(raw, upsample, decode, fit, infer, cover, aperture,
                                  flow, residuals, optics, heads)
    extra, _ = views.render(raw, upsample, decode, fit, sections)
    labels = [k for k, _ in old]+list(views.LABELS)
    pics = [p for _, p in old]+extra
    points = [joint.locate(q, infer) for q in pics]
    original = list(range(len(old)))
    selected = views.choose(pics[:len(old)], extra, points)
    previous = original+[len(old)+j for j in selected['added']]
    pics, pts, info = path.fill(raw, pics, points, record['baseline']['response'], len(old)+3,
                         infer, flow, solver)
    labels.extend('path-'+str(j+1) for j in range(len(info['steps'])))
    info['protected'] = path.retain(path.geometry(pts), info, previous, len(old)+3, solver)
    pics, pts, result = expand(raw, pics, pts, info['protected']['ids'], info['size'],
                             record['baseline']['response'], calibration, flow, infer, support, stable=stable)
    labels.extend('exterior-'+str(j+1) for j in range(len(result['steps'])))
    if transfer is not None:
        import portrait_region_transfer as regional
        pics, pts, current = regional.extend(raw, pics, pts, result['ids'], infer, transfer)
        labels.extend('transfer-'+str(j+1) for j in range(len(current['steps'])))
        result = dict(**current, exterior=result)
    if contour_lock is not None and not refine_surface:
        raise ValueError('Contour locking requires surface refinement')
    if refine_surface and surface is None:
        raise ValueError('Surface model required for refinement')
    if surface is not None:
        import portrait_conditional_surface as conditional
        bank, operator = surface
        parent = len(old)+len(extra)-1
        pics, pts, current = conditional.extend(raw, pics, pts, result['ids'], parent, infer,
                                               bank, operator)
        if refine_surface:
            clean_pics, clean_pts, clean = conditional.refine(raw, pics, pts, current, infer,
                                                               decode, fit.register)
            labels.extend('refined-'+str(j+1) for j in range(len(clean['steps'])))
            if contour_lock is not None:
                import portrait_contour_lock as lock
                pics, pts, current = lock.extend(raw, pics, pts, current, clean_pics, clean_pts,
                                               clean, infer, contour_lock)
                labels.extend('contour-'+str(j+1) for j in range(len(current['steps'])))
            else:
                pics, pts, current = clean_pics, clean_pts, clean
        else:
            labels.extend('surface-'+str(j+1) for j in range(len(current['steps'])))
        result = dict(**current, baseline=result)
    if quilt is not None:
        if elastic is not None:
            raise ValueError('Choose either joint texture sampling or elastic profiles')
        from portrait_gradient_quilt import extend as synthesize
        operator, bank = quilt
        pics, pts, current = synthesize(raw, pics, pts, result['ids'], infer, operator, bank, calibration)
        labels.extend('quilt-'+str(j+1) for j in range(len(current['steps'])))
        result = dict(**current, baseline=result)
    if elastic is not None:
        from portrait_elastic_profile import extend as vary
        pics, pts, current = vary(raw, pics, pts, result['ids'], infer, elastic, calibration)
        labels.extend('elastic-'+str(j+1) for j in range(len(current['steps'])))
        result = dict(**current, baseline=result)
    if rescue is not None:
        if surface is not None or exchange:
            raise ValueError('Gap rescue requires a fixed compatible selection')
        from portrait_gap_rescue import extend as recover
        pics, pts, current = recover(raw, pics, pts, result['ids'], infer, rescue)
        labels.extend('rescue-'+str(j+1) for j in range(len(current['steps'])))
        result = dict(**current, baseline=result)
    if exchange in ('anchored', 'broad'):
        if surface is not None:
            raise ValueError('Surface alternatives require source-aware exchange')
        from portrait_anchored_exchange import exchange as reselect
        selection = reselect(pts, result, calibration, broad=exchange == 'broad')
        result = dict(result, ids=selection['ids'], exchange=selection)
    elif exchange:
        from portrait_gallery_exchange import exchange as reselect
        if exchange is not True and exchange != 'flexible':
            raise ValueError('Unknown exchange mode')
        selection = reselect(pics, pts, result, exact=exchange is True)
        result = dict(result, ids=selection['ids'], exchange=selection)
    return [(labels[j], pics[j]) for j in result['ids']], result
