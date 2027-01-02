"""Register a sharp proposal using a spatial distribution over 2D displacements."""
import cv2
import numpy as np


OFFSETS = np.arange(-6, 7, dtype='f')


def features(image):
    small = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype('f'),
                       (128, 128), interpolation=cv2.INTER_AREA)
    def band(sigma):
        y = cv2.GaussianBlur(small, (0, 0), sigma)
        x = cv2.Sobel(y, -1, 1, 0, scale=.125)
        v = cv2.Sobel(y, -1, 0, 1, scale=.125)
        d = (y-cv2.GaussianBlur(y, (0, 0), 2*sigma))*.55
        norm = np.sqrt(1.+x*x+v*v+d*d)
        return np.stack((x/norm, v/norm, d/norm), -1)
    return np.concatenate((band(.8), band(1.8)), 2)


def costs(observation, prior, valid):
    """Compare signed gradients and center-surround responses in 44px windows."""
    if (observation.shape != (512, 512, 3) or prior.shape != observation.shape
            or observation.dtype != np.uint8 or prior.dtype != np.uint8
            or valid.shape != observation.shape[:2] or not np.isfinite(valid).all()):
        raise ValueError("expected supported BGR8 image pair")
    a, b = map(features, (observation, prior))
    mask = cv2.resize(valid.astype('f'), (128, 128), interpolation=cv2.INTER_AREA) >= .999
    b = np.pad(b, ((6, 6), (6, 6), (0, 0)), mode='reflect')
    m = np.pad(mask, 6)
    def window(z):
        v = cv2.boxFilter(z, -1, (11, 11), borderType=cv2.BORDER_CONSTANT)
        return cv2.resize(v, (32, 32), interpolation=cv2.INTER_LINEAR)
    result = np.empty((32, 32, 13, 13), 'f')
    for y in range(13):
        for x in range(13):
            roi = np.s_[y:y+128, x:x+128]
            weight = mask & m[roi]
            corr = window(np.einsum('ijk,ijk->ij', a, b[roi])*weight)
            energy = window((np.einsum('ijk,ijk->ij', a, a)+
                             np.einsum('ijk,ijk->ij', b[roi], b[roi]))*weight)
            result[:, :, y, x] = 2*corr/(energy+.32)-.003*((x-6)**2+(y-6)**2)
    return result


def beliefs(score, steps=4):
    """Sum-product on a four-neighbor lattice with separable displacement costs."""
    if score.shape != (32, 32, 13, 13) or not np.isfinite(score).all():
        raise ValueError("expected finite displacement scores")
    kernel = np.exp(-.5*((OFFSETS[:, None]-OFFSETS)/1.25)**2)
    unary = np.exp(10.*(score-score.max((2, 3), keepdims=True)))
    messages = np.ones((4, *score.shape), 'f')
    for _ in range(steps):
        joint = unary*messages.prod(0)
        fresh = np.empty_like(messages)
        for i, (axis, step) in enumerate(((0, 1), (0, -1), (1, 1), (1, -1))):
            update = kernel@(joint/messages[i ^ 1])@kernel
            update /= update.max((2, 3), keepdims=True)
            msg = np.roll(update, step, axis=axis)
            if not axis:
                msg[0 if step > 0 else -1] = 1.
            else:
                msg[:, 0 if step > 0 else -1] = 1.
            fresh[i] = .12+.88*msg
        messages = fresh
    joint = unary*messages.prod(0)
    return joint/joint.sum((2, 3), keepdims=True)


def fields(probability):
    """Tilt weak correspondences in opposite directions above and below the nose."""
    y, x = np.indices((32, 32), dtype='f')*16+7.5
    v, u = np.meshgrid(OFFSETS, OFFSETS, indexing='ij')
    h = np.tanh((y-286.)/40.)
    w = np.tanh((x-256.)/50.)
    for dx, dy in ((0., 0.), (h, 0.), (-h, 0.), (0., h), (0., -h),
                   (-h, w), (h, -w)):
        bias = np.asarray(dx)[..., None, None]*u+np.asarray(dy)[..., None, None]*v
        p = probability*np.exp(.38*bias)
        p /= p.sum((2, 3), keepdims=True)
        flow = np.stack([(p*k).sum((2, 3))*4 for k in (u, v)], 2)
        yield cv2.GaussianBlur(flow, (0, 0), .72)


def render(prior, valid, field):
    if field.shape != (32, 32, 2) or not np.isfinite(field).all():
        raise ValueError("invalid displacement grid")
    y, x = np.indices(valid.shape, dtype='f')
    zone = np.clip(2.-((x-256)/167.)**2-((y-280)/167.)**2, 0., 1.)
    support = cv2.distanceTransform((valid >= .999).astype('uint8'), cv2.DIST_L2, 5)
    delta = cv2.resize(field.astype('f'), (512, 512), interpolation=cv2.INTER_CUBIC)
    delta *= (zone*np.minimum(1., support/42.))[..., None]
    # Limit the two directional derivatives jointly to prevent foldovers.
    slope = np.hypot(*[np.linalg.norm(np.diff(delta, axis=i), axis=2).max() for i in (0, 1)])
    delta *= min(1., .78/max(float(slope), .001))
    return cv2.remap(prior, x+delta[..., 0], y+delta[..., 1],
                     cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def generate(raw, prior, valid):
    p = beliefs(costs(raw, prior, valid))
    return np.stack([prior]+[render(prior, valid, f) for f in fields(p)])


def refine(raw, aligned, valid, *, bounded=True):
    """Use two contrast bands to estimate residual displacements after registration."""
    if (raw.shape != (512, 512, 3) or aligned.shape != raw.shape
            or raw.dtype != np.uint8 or aligned.dtype != np.uint8
            or valid.shape != raw.shape[:2] or not np.isfinite(valid).all()):
        raise ValueError("expected aligned BGR8 pair and support")
    def plane(pic, sigma, normalized):
        gray = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')
        high = cv2.GaussianBlur(gray, (0, 0), sigma)
        detail = high-cv2.GaussianBlur(high, (0, 0), 9.)
        if normalized:
            scale = np.sqrt(cv2.GaussianBlur(detail**2, (0, 0), 7.)+9.)
            detail = 14.*np.tanh(detail/scale)
        return np.clip(128.+2*detail, 0, 255).astype('uint8')

    v, u = np.indices(valid.shape, dtype='f')
    mask = np.minimum(1., cv2.distanceTransform((valid >= .999).astype('uint8'),
                                                 cv2.DIST_L2, 5)/24.)
    mask *= np.clip(2.-((u-256)/160.)**2-((v-280)/164.)**2, 0., 1.)
    views = []
    for sigma, normalized in ((.65, False), (1.6, True), (3.5, True)):
        target = plane(raw, .65, normalized)
        source = plane(aligned, sigma, normalized)
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        flow = dis.calc(target, source, None)
        inverse = dis.calc(source, target, None)
        error = flow+cv2.remap(inverse, u+flow[..., 0], v+flow[..., 1], cv2.INTER_LINEAR)
        reliability = 1./(1.+np.sum(error*error, 2)/16.)
        for checked in (False, True):
            f = cv2.GaussianBlur(flow*reliability[..., None] if checked else flow,
                                 (0, 0), 3.5 if checked else 2.)
            f *= np.minimum(1., 14./np.maximum(.01, np.linalg.norm(f, axis=2, keepdims=True)))
            f *= mask[..., None]
            if bounded:
                # Clip local changes before smoothing and respect unsupported pixels.
                f = cv2.GaussianBlur(f, (0, 0), 5.)*mask[..., None]
                slope = np.hypot(*[np.linalg.norm(np.diff(f, axis=i), axis=2).max()
                                  for i in (0, 1)])
                f *= min(1., .35/max(.001, float(slope)))
            views.append(cv2.remap(aligned, u+f[..., 0], v+f[..., 1],
                                   cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101))
    return np.stack(views)


def distinct_sources(screen, similarities, group_size=8):
    """Retain at most one deformation of any underlying generated face."""
    from portrait_rank_transfer_1087 import rank
    if type(group_size) is not int or group_size < 1:
        raise ValueError("expected a positive group size")
    filtered = dict(screen)
    filtered['links'] = [(a, b) for a, b in screen['links'] if a//group_size != b//group_size]
    return rank(filtered, similarities)