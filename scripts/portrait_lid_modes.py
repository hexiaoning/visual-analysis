"""Local eye, nasal and lip motion conditioned on 32px sensor integrals."""
import cv2
import numpy as np

from portrait_phase_correction import ROI, project_face
from portrait_preimage import BlockMeanCamera
from portrait_shape_statistics import frame

# Complementary directions rather than separately crossing every attribute.
DIRECTIONS = ((1, 1, 1), (-1, -1, -1), (1, -1, -1), (-1, 1, 1),
              (1, 1, -1), (-1, -1, 1), (-1, 1, -1), (1, -1, 1))


def _basis(points):
    eyes, u, v, scale = frame(points)
    y, x = np.indices((320, 288), 'f')+112

    def axes(center):
        dx, dy = x-float(center[0]), y-float(center[1])
        return dx*u[0]+dy*u[1], dx*v[0]+dy*v[1]

    def window(a, b):
        # Compact support with a smooth edge.
        r = np.clip(1.-a*a-b*b, 0., 1.)
        return r*r

    lids = np.zeros_like(x)
    for eye in eyes:
        a, b = axes(eye)
        lids += np.tanh(b/9.)*window(a/58., b/46.)
    a, b = axes(points[54])
    wings = np.tanh(a/16.)*window(a/64., (b-5.)/45.)
    a, b = axes((points[90]+points[94])*.5)
    mask = window(a/94., b/58.)
    jaw = (np.tanh(b/12.)-.55*np.sin(a/26.)**2)*mask
    width = np.tanh(a/28.)*mask
    return np.float32([6.*lids[..., None]*v, 7.*wings[..., None]*u,
                       7.*jaw[..., None]*v+4.*width[..., None]*u])


def _mean(a):
    return a.reshape(20, 16, 18, 16).mean((1, 3))


def _condition(pic, modes):
    # For a small displacement d the first-order luma change is grad I . d.
    # Regress this measurement out using a spatially smooth gradient update.
    z = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')
    z = cv2.GaussianBlur(z, (0, 0), 1.8)
    g = np.stack([cv2.Sobel(z, cv2.CV_32F, dx, 1-dx, scale=.125)
                  for dx in (1, 0)], axis=2)
    power = _mean((g*g).sum(2))
    result = []
    for mode in modes:
        field = mode.copy()
        for _ in range(3):
            err = _mean((field*g).sum(2))
            weight = cv2.resize(err/(power+5.), (288, 320), interpolation=cv2.INTER_NEAREST)
            field -= cv2.GaussianBlur(weight[..., None]*g, (0, 0), 3.)
        result.append(field)
    return np.stack(result)


def fields(base, points):
    data = np.asarray(points, dtype='f')
    if (base.dtype != np.uint8 or base.shape != (512, 512, 3)
            or data.shape != (98, 2) or not np.isfinite(data).all()):
        raise ValueError('Invalid aligned draft or landmarks')
    modes = _condition(base[ROI], _basis(data))
    y, x = np.indices(modes.shape[1:3], 'f')
    fade = np.clip(np.minimum.reduce([x, 287-x, y, 319-y])/32., 0., 1.)
    modes *= (fade**2*(3.-2.*fade))[None, ..., None]
    for flags in DIRECTIONS:
        d = np.einsum('i,ihwc->hwc', np.float32(flags), modes)
        # Bound each partial derivative of the bilinear displacement field.
        slopes = [float(np.max(np.sum(np.diff(d, axis=a)**2, axis=2))) for a in (0, 1)]
        d *= min(1., .82/max(.001, sum(slopes)**.5))
        yield d


def alternatives(raw, base, points):
    if raw.shape != (32, 32, 3) or not BlockMeanCamera(16).contains(raw, base):
        raise ValueError('One matching 32px observation required')
    y, x = np.indices((320, 288), 'f')+112
    for d in fields(base, points):
        draft = base.copy()
        draft[ROI] = cv2.remap(base, x+d[..., 0], y+d[..., 1], cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)
        yield project_face(raw, base, draft)



def prioritize(info, side):
    """Prefer a high-band-only update for detailed inputs when energy survives."""
    if side not in (32, 64, 128):
        raise ValueError('Unsupported resolution')
    old = info['ids']
    f = info['diagnostics'][5]
    if side == 128 and f['eligible'] and f['strength'] >= .86:
        return [5]+[j for j in old if info['edges'][5][j]]
    return list(old)


def extend(pictures, points, initial):
    """Keep the selected center and evaluate all additions against the same draft."""
    import portrait_expression_sampler as sampler

    if len(pictures) != 15 or np.shape(points) != (15, 98, 2):
        raise ValueError('Expected seven drafts and eight local motions')
    states, graph = sampler.graph(pictures, points)
    keep = list(initial)
    if (not keep or len(set(keep)) != len(keep) or any(
            not 0 <= i < 7 or not graph['diagnostics'][i]['eligible']
            or not all(graph['edges'][i][j] for j in keep if j != i) for i in keep)):
        raise ValueError('Incompatible draft selection')
    for i in range(7, 15):
        if graph['diagnostics'][i]['eligible'] and all(graph['edges'][i][j] for j in keep):
            keep.append(i)
    return dict(**graph, ids=keep, states=states.tolist(), points=np.asarray(points).tolist())


def predict(raw, upsample, decode, fit, infer):
    """Only a single observation and fixed local operators enter this path."""
    import portrait_cell_fit as cell
    from portrait_shape_statistics import locate

    images, data, report = cell.proposals(raw, upsample, decode, fit, infer)
    names = list(cell.NAMES)
    data['ids'] = prioritize(data, len(raw))
    if len(raw) == 32:
        images.extend(alternatives(raw, images[3], data['points'][3]))
        names.extend('motion-'+str(i+1) for i in range(8))
        marks = data['points']+[locate(pic, infer).tolist() for pic in images[7:]]
        data = extend(images, marks, data['ids'])
    return [(names[i], images[i]) for i in data['ids']], dict(**data, fit=report)
