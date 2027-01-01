"""Low-light monochrome block camera and its compatible portrait proposals."""
import cv2
import numpy as np


def _check(image):
    if image.dtype != np.uint8 or image.shape != (512, 512):
        raise ValueError("Expected 512x512 monochrome bytes")


def _size(side, levels):
    if (type(side) is not int or side not in (4, 8, 16, 32)
            or type(levels) is not int or not 2 <= levels <= 256):
        raise ValueError("Invalid block count or quantizer")
    return 512//side


def _sums(x, side):
    n = 512//side
    return x.reshape(side, n, side, n).sum((1, 3), dtype=np.int64)


def observe(image, side, levels):
    _check(image)
    n = _size(side, levels)
    return (_sums(image, side)*levels//(256*n*n)).astype(np.uint8)


def _bounds(observed, levels):
    side = len(observed)
    n = _size(side, levels)
    if (observed.shape != (side, side) or observed.dtype != np.uint8
            or observed.max() >= levels):
        raise ValueError("Invalid quantized observation")
    low = observed.astype(np.int64)*256*n*n
    return (low+levels-1)//levels, (low+256*n*n-1)//levels


def distances(observed, levels, library_means):
    """Minimum RMS change required by the observation intervals before clipping."""
    lo, hi = _bounds(observed, levels)
    n = 512//len(observed)
    x = np.asarray(library_means)
    if x.ndim != 3 or x.shape[1:] != lo.shape or not np.isfinite(x).all():
        raise ValueError("Expected stack of block means")
    delta = x-np.clip(x, lo/(n*n), hi/(n*n))
    return np.sqrt(np.mean(delta*delta, (1, 2)))


def project(observed, levels, proposal):
    """Correct a low-frequency field, then constrain every quantized block exactly."""
    _check(proposal)
    lo, hi = _bounds(observed, levels)
    side = len(observed)
    n = 512//side
    x = proposal.astype('f')
    for _ in range(8):
        p = np.rint(x).astype(np.uint8)
        s = _sums(p, side)
        delta = np.clip(s, lo, hi)-s
        if not delta.any():
            return p
        change = delta.astype('f')/(n*n)
        x += cv2.resize(change, (512, 512), interpolation=cv2.INTER_CUBIC)
        np.clip(x, 0., 255., out=x)
    p = np.rint(x).astype(np.uint8)
    s = _sums(p, side)
    for row, col in np.argwhere((s < lo) | (s > hi)):
        patch = p[row*n:(row+1)*n, col*n:(col+1)*n]
        # Integer offsets monotonically traverse all quantization bins.
        # When above the bin, search the inverted values so we hit the
        # upper edge first instead of darkening the whole block to its floor.
        high = s[row, col] > hi[row, col]
        goal = 255*n*n-hi[row, col] if high else lo[row, col]
        a, b = 0, 255
        base = patch.astype(np.int16)
        if high:
            base = 255-base
        while a < b:
            mid = (a+b)//2
            if np.clip(base+mid, 0, 255).sum() < goal:
                a = mid+1
            else:
                b = mid
        corrected = np.clip(base+a, 0, 255)
        patch[:] = 255-corrected if high else corrected
    if not np.array_equal(observe(p, side, levels), observed):
        raise ArithmeticError("Failed to reproduce observation")
    return p


def compose(first, second, mix):
    """Blend independently sampled textures along a smooth bidirectional warp."""
    _check(first)
    _check(second)
    if not .25 <= mix <= .75:
        raise ValueError("Expected a nontrivial mixture")
    grid = np.indices(first.shape, dtype='f')[::-1].transpose(1, 2, 0)
    net = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)

    def move(a, b, weight):
        flow = net.calc(a, b, None)
        motion = cv2.GaussianBlur(flow, (31, 31), 6.)
        return cv2.remap(a, grid-weight*motion, None, cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_REFLECT_101).astype('f')
    a = move(first, second, mix)
    b = move(second, first, 1.-mix)
    base = (1.-mix)*a+mix*b
    fine = a-cv2.GaussianBlur(a, (9, 9), 1.4)
    return np.rint(base+.5*mix*fine).clip(0, 255).astype(np.uint8)


def pairs(observed, levels, library_means, descriptors, count):
    """Pair complementary local codes within the observation's closest neighbours."""
    cost = distances(observed, levels, library_means)
    if (type(count) is not int or count < 1 or count*2 > len(cost)
            or descriptors.ndim != 2 or len(descriptors) != len(cost)
            or not np.isfinite(descriptors).all()):
        raise ValueError("Invalid proposal budget or codebook")
    indices = np.argsort(cost, kind='stable')[:max(64, 4*count)]
    d = descriptors[indices].astype(float)
    d -= d.mean(1, keepdims=True)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1.e-8)
    distance = np.maximum(0., 1.-d@d.T)
    penalty = cost[indices]/max(1., np.median(cost[indices]))
    free = np.ones(len(indices), bool)
    separation = np.zeros(len(indices))
    result = []
    for _ in range(count):
        i = np.argmax(np.where(free, separation-.35*penalty, -np.inf))
        free[i] = False
        j = np.argmin(np.where(free, distance[i]+.35*penalty, np.inf))
        free[j] = False
        result.append((int(indices[i]), int(indices[j])))
        closest = np.minimum(distance[i], distance[j])
        separation = closest if len(result) == 1 else np.minimum(separation, closest)
    return result


def minimum_budget(vectors, threshold):
    """Necessary budget for a finite cosine test, independent of candidate images.

    If one unit vector passes k references, the sum of those references has
    norm at least k*threshold. Bound its squared norm by summing the k largest
    row sums after each row keeps only its k largest Gram entries.
    """
    x = np.asarray(vectors, dtype=float)
    if (x.ndim != 2 or not len(x) or not np.isfinite(x).all()
            or not 0. < threshold <= 1.
            or np.any(np.linalg.norm(x, axis=1) > 1.00001)):
        raise ValueError("Expected nonempty unit-ball descriptors and cosine cutoff")
    row_bounds = np.sort(x@x.T, axis=1)[:, ::-1].cumsum(axis=1)
    cap = 1
    for k in range(2, len(x)+1):
        upper = np.sort(row_bounds[:, k-1])[-k:].sum()
        if upper+1.e-6*k*k >= (k*threshold)**2:
            cap = k
    return (len(x)+cap-1)//cap


def condition(observed, levels, prior):
    """Transfer a measured low-frequency residual while keeping the prior's detail."""
    _check(prior)
    lo, hi = _bounds(observed, levels)
    n = 512//len(observed)
    y = prior.astype('f')
    for _ in range(3):
        sums = y.reshape(len(lo), n, len(lo), n).mean((1, 3))
        residual = np.clip(sums, lo/(n*n), hi/(n*n))-sums
        y += cv2.resize(residual.astype('f'), (512, 512), interpolation=cv2.INTER_CUBIC)
        np.clip(y, 0., 255., out=y)
    # Subdue fine-scale texture when it is inconsistent with measured edges.
    if n <= 32:
        middle = ((lo+hi)*(.5/(n*n))).astype('f')
        guide = cv2.resize(middle, (512, 512), interpolation=cv2.INTER_CUBIC)
        high = y-cv2.GaussianBlur(y, (0, 0), n*.5)
        def rms(a):
            return np.sqrt(cv2.boxFilter(a*a, -1, (2*n+1, 2*n+1))+1.)
        signal = guide-cv2.GaussianBlur(guide, (0, 0), n*.5)
        keep = np.clip(.55*rms(signal)/rms(high), .18, .8)
        y = guide+keep*high
    return project(observed, levels, np.rint(y).clip(0, 255).astype(np.uint8))


def refine(observed, levels, anchor, proposals):
    """Add sharp model detail to four conditioned views with exact camera replay."""
    _check(anchor)
    if proposals.shape != (4, 512, 512) or proposals.dtype != np.uint8:
        raise ValueError("Expected four conditioned views")
    x = anchor.astype('f')
    size = 512//len(observed)
    detail = x-cv2.GaussianBlur(x, (0, 0), size*.25)

    def rms(z):
        return np.sqrt(cv2.boxFilter(z*z, -1, (size*2+1, size*2+1))+1.)

    results = []
    for y in proposals.astype('f'):
        local = y-cv2.GaussianBlur(y, (0, 0), size*.25)
        residual = local+.8*detail
        corrected = y-local+residual*np.clip(rms(detail)/rms(residual), .65, 1.5)
        results.append(project(observed, levels, np.rint(corrected).clip(0, 255).astype(np.uint8)))
    return np.stack(results)
