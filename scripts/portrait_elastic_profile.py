"""Propose larger eye, brow, nose and lip variations from a single observation."""
import ctypes
from pathlib import Path
import cv2
import numpy as np

import portrait_joint_envelopes as joint
from portrait_expression_sampler import graph
from portrait_path_cover import geometry


class Inverter:
    def __init__(self, path):
        path = Path(path)
        if not path.is_absolute():
            raise ValueError('Expected an absolute path')
        self.dll = ctypes.CDLL(str(path.resolve(strict=True)))
        data = np.ctypeslib.ndpointer(np.float64, flags=('C_CONTIGUOUS', 'ALIGNED'))
        field = np.ctypeslib.ndpointer(np.float32, flags=('C_CONTIGUOUS', 'ALIGNED', 'WRITEABLE'))
        self.run = self.dll.InvertProfile
        self.run.argtypes = [data, ctypes.c_double, field, data]
        self.run.restype = ctypes.c_int

    def grid(self, displacement, limit=.42):
        p = np.require(displacement, dtype=float, requirements=['C', 'A'])
        if p.shape != (37, 33, 2):
            raise ValueError('Expected a full 37x33 displacement field')
        out = np.empty((320, 288, 2), np.float32)
        values = np.empty(4)
        status = self.run(p, limit, out, values)
        if status != 0 or not np.isfinite(values).all():
            raise ValueError('Invalid or inaccurate inverse warp')
        return out, values


def _spectrum(n):
    modes = np.arange(1, n+1, dtype=float)*np.pi/(n+1)
    return (np.sin(np.outer(np.arange(1, n+1), modes))*np.sqrt(2./(n+1)),
            4*np.sin(modes*.5)**2)


def _rows():
    # Derivatives of the landmark functionals in the eye coordinate frame.
    # Pin both eye centers so the frame and interocular scale stay fixed.
    h, v = np.zeros((2, 6, 98))
    for a in (60, 68):
        v[0, a+5:a+8] = 1/6
        v[0, a+1:a+4] = -1/6
    v[1, 60:76] = 1/16
    v[1, 33:51] = -1/18
    h[2, 55], h[2, 59] = -1., 1.
    h[3, 76], h[3, 82] = -1., 1.
    v[4, 93:96], v[4, 89:92] = 1/3, -1/3
    v[5, [90, 94]], v[5, [76, 82]] = .5, -.5
    pin = np.zeros((4, 98))
    pin[0, 60:68], pin[1, 68:76] = 1/8, 1/8
    pin[2, 55:60], pin[3, 76:88] = 1/5, 1/12
    zero = np.zeros_like(pin)
    return np.vstack((h, pin, zero)), np.vstack((v, zero, pin))


def interpolation(points):
    coords = (np.asarray(points, float)-128.)/8.
    dx = np.maximum(0., 1.-np.abs(coords[:, 0, None]-np.arange(1, 32)))
    dy = np.maximum(0., 1.-np.abs(coords[:, 1, None]-np.arange(1, 36)))
    return (dy[:, :, None]*dx[:, None, :]).reshape(len(points), -1)


def basis(points):
    """Minimum screened bending energy subject to six relative displacements.

    Solve on interior nodes with a zero boundary. The sine transform
    diagonalizes the grid Laplacian. Only a 14x14 system is dense. A small
    ridge keeps a closed mouth or eyelid from making the solve singular.
    """
    _, u, v, scale = joint.frame(points)
    h, w = _rows()
    sample = interpolation(points)
    eye_x, eye_y = h@sample, w@sample
    constraints = np.stack((u[0]*eye_x+v[0]*eye_y, u[1]*eye_x+v[1]*eye_y), 1)
    sy, ly = _spectrum(35)
    sx, lx = _spectrum(31)
    kernel = 1./(.085+ly[:, None]+lx)**2
    transformed = sy.T@constraints.reshape(-1, 2, 35, 31)@sx
    response = (sy@(kernel*transformed)@sx.T).reshape(len(h), -1)
    matrix = constraints.reshape(len(h), -1)@response.T
    rhs = np.eye(len(h), 6)*scale
    weights = np.linalg.solve(matrix+np.eye(len(h))*.002, rhs)
    result = (weights.T@response).reshape(6, 2, 35, 31).transpose(0, 2, 3, 1)
    return np.pad(result, ((0, 0), (1, 1), (1, 1), (0, 0)))


def shade(raw, draft):
    """Distribute block-mean compensation away from deep shadows and highlights."""
    pixels = draft[joint.ROI].astype(np.float32)
    target = raw[7:27, 7:25].astype(np.float32)
    luminance = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)/255.
    response = .30+2.8*luminance*(1.-luminance)
    mean = cv2.resize(response, (18, 20), interpolation=cv2.INTER_AREA)
    weight = (response/cv2.resize(mean, (288, 320), interpolation=cv2.INTER_LINEAR))[..., None]
    weight = np.clip(weight, .3, 1.5)
    field = np.zeros_like(target)
    current = pixels
    for _ in range(12):
        residual = target-cv2.resize(current, (18, 20), interpolation=cv2.INTER_AREA)
        if np.max(np.abs(residual)) < .25:
            break
        field += .92*residual
        current = np.clip(pixels+weight*cv2.resize(field, (288, 320), interpolation=cv2.INTER_CUBIC), 0., 255.)
    out = draft.copy()
    out[joint.ROI] = np.rint(current).astype('u1')
    return out


def render(raw, q, fields, offset, operator, *, weighted=True):
    delta = np.asarray(offset, float)
    if (delta.shape != (6,) or not np.isfinite(delta).all() or np.max(abs(delta)) > 32.
            or fields.shape != (6, 37, 33, 2) or not joint.CAMERA.contains(raw, q)):
        raise ValueError('Bad motion request')
    grid, details = operator.grid(np.einsum('k,kxyc->xyc', delta, fields))
    draft = q.copy()
    draft[joint.ROI] = cv2.remap(q, grid, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if weighted and np.any(delta):
        draft = shade(raw, draft)
    return joint.project_face(raw, q, draft), details


# Changes in pixels at a 128px interocular distance.
AMPLITUDE = np.array([7., 10., 15., 21., 10., 12.])


def moves(states, valid):
    """Push each signed marginal past its observed range, retaining a whole face."""
    middle = np.median(states[valid], 0)
    diff = states-middle
    for k in range(6):
        for sign in (-1., 1.):
            # Prefer a parent already moving toward this tail, but penalize
            # collateral changes and avoid pushing an almost closed contour.
            value = sign*diff[:, k]-.18*np.linalg.norm(diff, axis=1)
            if k in (0, 4):
                value -= np.maximum(0., 4.-states[:, k]*joint.SCALES[k])*.30
            parent = max(valid, key=lambda i: value[i])
            yield parent, k, sign*np.eye(6)[k]*AMPLITUDE[k]


def extend(raw, pics, points, previous, infer, operator, calibration, *, weighted=True):
    from portrait_exterior_support import population, select
    n = len(pics)
    if (not 1 <= n <= 120 or len(points) != n or raw.shape != (32, 32, 3)
            or raw.dtype != np.uint8 or not all(joint.CAMERA.contains(raw, q) for q in pics)):
        raise ValueError('Expected registered versions of one image')
    output, pts = list(pics), list(points)
    _, info = graph(output, pts)
    valid = [j for j, r in enumerate(info['diagnostics']) if r['eligible']]
    if not valid:
        raise ValueError('No eligible parents')
    x = geometry(pts)
    goals = population(np.median(x[valid], 0), calibration)
    fields = {}
    steps = []

    def probe(parent, axis, delta):
        if parent not in fields:
            fields[parent] = basis(pts[parent])
        pic, details = render(raw, output[parent], fields[parent], delta, operator, weighted=weighted)
        if not joint.CAMERA.contains(raw, pic):
            raise ArithmeticError('Input changed')
        try:
            p = joint.locate(pic, infer)
            observed = geometry([p])[0]
            graph([pic], [p])
        except ValueError:
            return
        steps.append(dict(parent=parent, axis=axis, offset=delta.tolist(), grid=details.tolist(),
                          response=((observed-x[parent])*joint.SCALES).tolist()))
        output.append(pic)
        pts.append(p)

    for parent, k, delta in moves(x, valid):
        probe(parent, k, delta)
    _, info = graph(output, pts)
    measured = geometry(pts)
    # The camera and detector attenuate intended motions. Learn the response
    # of this input, then steer toward joint calibration residuals still missed.
    ok = [i for i, r in enumerate(info['diagnostics']) if r['eligible']]
    usable = [steps[j-n] for j in ok if j >= n]
    if usable:
        u = np.asarray([s['offset'] for s in usable])/AMPLITUDE
        y = np.asarray([s['response'] for s in usable])/joint.SCALES
        jac = np.linalg.solve(u.T@u+.30*np.eye(6), u.T@y+.30*np.eye(6)).T
        near = np.mean((goals[:, None]-measured[ok])**2, axis=2).min(1)
        for _ in range(8):
            t = goals[near.argmax()]
            if near.max() < 1.e-5:
                break
            # Solve the same regularized system for each possible parent.
            target = t-x[valid]
            controls = np.clip(np.linalg.solve(jac.T@jac+.10*np.eye(6), jac.T@target.T).T, -1., 1.)
            gaps = np.mean((controls@jac.T-target)**2, axis=1)+.012*(controls**2).sum(1)
            index = gaps.argmin()
            probe(valid[index], -1, controls[index]*AMPLITUDE)
            near = np.minimum(near, np.mean((goals-t)**2, axis=1))
    _, info = graph(output, pts)
    measured = geometry(pts)
    ids, trace = select(measured, goals, info, previous, n, limit=6)
    return output, pts, dict(**info, prior=list(previous), ids=ids, start=n, steps=steps, trace=trace)
