"""Single-image direction-sensitive reconstruction of broad edge transitions."""
import cv2
import numpy as np


def blur(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


def gray(pic):
    if pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
        raise ValueError('expected aligned BGR8 crop')
    return cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')


def ridge(y, sigma):
    """Estimate normal direction and zero crossing of a blurred step."""
    z = blur(y, sigma)
    x, v = [cv2.Sobel(z, -1, j, 1-j, scale=.125) for j in (1, 0)]
    norm = np.sqrt(x*x+v*v+.09)
    ux, uy = x/norm, v/norm
    xx, xy, yy = [cv2.Sobel(g, -1, j, 1-j, scale=.125)
                  for g, j in ((x, 1), (x, 0), (v, 0))]
    curve = (xx*ux+2*xy*uy)*ux+yy*uy*uy
    return x, v, norm, -sigma*curve/norm


def generate(raw, prior):
    from portrait_contour_969 import screen_route
    gray(raw)
    p = gray(prior)
    clean = screen_route(raw)[0]
    y = gray(clean)
    light = prior.astype('f')+.65*blur(clean.astype('f')-prior, 16.)
    residual = np.zeros_like(y)
    shape = np.zeros((3,*y.shape), 'f')
    for sigma in (2., 4., 8.):
        x, v, n, phase = ridge(y, sigma)
        u, w, m, anchor = ridge(p, sigma)
        agree = np.clip((x*u+v*w)/(n*m), 0., 1.)
        # Remove contrast already present at the same position in the prior.
        scale = np.maximum(n-.3, 0.)*sigma
        amp = np.minimum(scale, 20.)
        common = np.minimum(amp, np.maximum(m-.3, 0.)*sigma)*agree
        residual += (amp*np.tanh(phase*1.7)-common*np.tanh(anchor*1.7))*.53
        # Move only the estimated broad transition, not the entire face.
        for j, bias in enumerate((0., -.70, .70)):
            shape[j] += amp*(np.tanh((phase+bias)*2.)-np.tanh(phase))*.55

    def render(z):
        delta = z-blur(z, 12.)
        result = light+np.clip(delta, -30., 30.)[..., None]
        return np.clip(np.rint(result), 0, 255).astype(np.uint8)
    return np.stack([prior, render(residual), render(residual+shape[0]),
                     render(residual+shape[1]), render(residual+shape[2]),
                     render(.5*residual)])


def audit(rows, key):
    """Counts use all requested comparisons even when a window is missing."""
    if not rows or key not in ('fixed', 'local', 'rigid'):
        raise ValueError('expected nonempty supported comparisons')
    counts = dict(total=len(rows), available=0, appearance=0, gradient=0, detail=0,
                  appearance_gradient=0, joint=0)
    for row in rows:
        if not np.isfinite(row['s']):
            raise ValueError('non-finite appearance score')
        appearance = row['s'] >= .4
        counts['appearance'] += int(appearance)
        pair = row[key]
        if pair is None:
            continue
        if not np.isfinite(pair['g']) or type(pair['detail']) is not bool:
            raise ValueError('invalid comparison')
        counts['available'] += 1
        gradient = pair['g'] >= .55
        counts['gradient'] += int(gradient)
        counts['detail'] += int(pair['detail'])
        counts['appearance_gradient'] += int(appearance and gradient)
        counts['joint'] += int(appearance and gradient and pair['detail'])
    return counts


def rigid_offset(first, second, radius=3):
    """One diagnostic shift for all features, estimated without detail scores."""
    from portrait_pose_control_1012 import WINDOWS
    if type(radius) is not int or not 0 <= radius <= 8:
        raise ValueError('invalid radius')
    g, _, valid = first
    h, _, support = second
    # Only use points visible under every displacement. Do not allow a
    # candidate to improve correlation by shifting evidence outside a crop.
    common = cv2.erode(valid.astype('uint8'), np.ones((2*radius+1,)*2,'uint8')).astype(bool)
    shared = common & support
    surface = np.zeros((2*radius+1,)*2, dtype=float)
    for x, y, w in WINDOWS:
        mask = shared[y:y+88,x:x+w].astype('f')
        if mask.sum() < 64:
            continue
        patch = h[y:y+88,x:x+w]*mask[...,None]
        region = g[y-radius:y+88+radius, x-radius:x+w+radius]
        energy = cv2.matchTemplate((region*region).sum(-1),mask,cv2.TM_CCORR)
        normal = np.sqrt(np.maximum(energy,0.)*np.sum(patch*patch)+1.)
        surface += cv2.matchTemplate(region,patch,cv2.TM_CCORR)/normal
    dy, dx = np.indices(surface.shape)-radius
    k = np.argmax(surface-.0001*(dx*dx+dy*dy))
    return int(dx.flat[k]), int(dy.flat[k])


def registered(first, second, radius=3):
    from portrait_pose_control_1012 import compare
    dx, dy = rigid_offset(first, second, radius)
    shifted = tuple(np.roll(x,(-dy,-dx),axis=(0,1)) for x in first)
    return (dx, dy), compare(shifted,second)


def fallback(primary, secondary, *, margin=.005):
    """Try a contour proposal only when fusion abstains or returns the prior."""
    from portrait_joint_screen_1040 import select_candidates
    if not np.isfinite(margin) or margin < 0:
        raise ValueError("invalid minimum replay improvement")
    chosen = select_candidates(primary, maximize_coverage=True)
    if chosen and chosen != [0]:
        return 'fusion', chosen
    ids = secondary['ids']
    if len(ids) == 1:
        row = secondary['rows'][ids[0]]
        prior = primary['rows'][0]
        if (row['clear'] and row['detector'] >= .32 and min(row['eye'], row['train']) >= .55
                and (not chosen or (row['eye'] > prior['eye']+margin and
                                    row['train'] > prior['train']+margin))):
            return 'edge', ids
    return 'fusion', chosen