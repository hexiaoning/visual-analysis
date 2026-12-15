"""Research only. Separate two equally weighted resampled exposures in a single crop.

This model assumes independent similarity transforms, bilinear interpolation and
1/32-pixel phase rounding, *before* averaging. A single continuously blurred
exposure need not contain these signatures. No reference or model is loaded.
"""
import cv2
import numpy as np

from portrait_screen_hypotheses import _check
from portrait_screen_alternatives import band
from portrait_shared_appearance import separated


def _response(raw, axis):
    second = np.diff(raw.astype(np.float32), 2, axis=axis)
    v = np.mean(np.abs(second), axis=2)
    pad = ((0, 0), (1, 1)) if axis else ((1, 1), (0, 0))
    v = np.pad(v, pad, mode="reflect")
    local = cv2.GaussianBlur(v, (0, 0), 5.)
    v = (v - local) / (local + .3)
    w = np.hanning(512).astype('f')**.4
    return v * w[:, None] * w[None, :]


def _harmonics(raw):
    # Phase rounding introduces a weak periodic error along the intensity gradient.
    y = raw.astype('f').mean(2)
    g = cv2.GaussianBlur(y, (0, 0), 1.2)
    w = np.hanning(512).astype('f')**.25
    z = y - cv2.GaussianBlur(y, (0, 0), .75)
    v = z * w[:, None] * w[None, :] / (.3 + cv2.GaussianBlur(np.abs(z), (0, 0), 5.))

    def ft(axis):
        r = np.gradient(g, axis=axis)
        return np.fft.fft2(v*r/(1. + np.abs(r)), s=(1024, 1024), axes=(0, 1))
    return ft(1), ft(0)


def _subpixel(row):
    left, center, right = row
    return float(.5*(left-right) / min(left+right-2*center, -1.e-6))


def _same_harmonic(grids, tolerance):
    """The 32nd harmonic wraps every 16 cycles on a 512-pixel crop."""
    a, b = np.asarray(grids)[:, :2]
    return any(np.linalg.norm((a+sign*b+8) % 16-8) < tolerance for sign in (1, -1))


def _refine(ax, ay, candidates, allow_coarse=False):
    """Lock coarse peaks to the 32nd harmonic and unwrap the two phases."""
    def half(a, b):
        return np.array([a+b, a-b])*.5

    rows = []
    coarsened = False
    for x, y, tx, ty in candidates:
        i, j = np.mgrid[-12:13, -12:13]
        a, b = int(round(x*64))+i, int(round(y*64))+j
        sx, sy = ax[b % 1024, a % 1024], ay[a % 1024, (-b) % 1024]
        total = np.sqrt(np.abs(sx)*np.abs(sy))
        total += .65*np.sqrt(abs(ax[(2*b) % 1024, (2*a) % 1024]) *
                             abs(ay[(2*a) % 1024, (-2*b) % 1024]))
        ij = np.unravel_index(total.argmax(), total.shape)
        p, q = ij
        if max(abs(p-12), abs(q-12)) >= 12 or total[ij] < max(100., 4.*np.median(total)):
            # One grid may have its 32nd harmonic near DC, masked by shading.
            # Retain its direct phase only if both fundamentals are strong.
            if not allow_coarse or coarsened:
                return []
            rows.append([x, y, tx, ty])
            coarsened = True
            continue
        u, v = a[ij]/64, b[ij]/64
        rx = u + _subpixel(np.log(total[p-1:p+2, q]+.001))/64
        ry = v + _subpixel(np.log(total[p, q-1:q+2]+.001))/64
        t = (np.angle([sx[ij], sy[ij]])/(2.*np.pi)-.25)/32 + half(u-rx, v-ry)
        target = np.array([tx, ty]) + half(x-rx, y-ry)
        t += np.round((target-t)*32)/32
        rows.append([float(rx), float(ry), *map(float, t)])
    # A second copy of the same wrapping peak is insufficient evidence.
    if _same_harmonic(rows, .25):
        return []
    return rows


def _peaks(raw):
    spectra = []
    for axis in (1, 0):
        padded = np.pad(_response(raw, axis), ((0, 1536), (0, 1536)))
        ft = cv2.dft(padded, flags=cv2.DFT_COMPLEX_OUTPUT)
        spectra.append(np.fft.fftshift(ft[:, :, 0]+1j*ft[:, :, 1]))
    u, v = np.mgrid[160:960, -320:320]
    ax, ay = spectra[0][1024+v, 1024+u], spectra[1][1024+u, 1024-v]
    fundamental = np.sqrt(np.abs(ax)*np.abs(ay))
    if fundamental.max() < 400:
        return [], False

    def both(x, y):
        h = spectra[0][(1024+y) % 2048, (1024+x) % 2048]
        k = spectra[1][(1024+x) % 2048, (1024-y) % 2048]
        return np.sqrt(np.abs(h)*np.abs(k))

    second, third = both(u*2, v*2), both(u*3, v*3)
    score = np.sqrt(fundamental * (fundamental+.60*second+.28*third))
    qx, qy = _harmonics(raw)
    sy, sx = np.mgrid[:1024, :1024]
    hm = np.sqrt(np.abs(qx)*np.abs(qy[sx, -sy]))
    weighted = hm + .65*hm[(2*sy) % 1024, (2*sx) % 1024]
    envelope = cv2.dilate(weighted.astype('f'), np.ones((17, 17), 'u1'))
    corr = envelope[(v*16) % 1024, (u*16) % 1024]
    weak = fundamental.max() < 1700
    if weak:
        strength = (fundamental*second*third)**.333*corr + .05*score*corr
    else:
        strength = score*corr**.5
    score[(np.abs(v) > .45*u) | (u < 58*4)] = 0.

    def choose(strength, avoid_alias):
        strength[score == 0.] = 0.
        candidates = []
        strong = True
        for _ in range(2):
            i, k = np.unravel_index(strength.argmax(), score.shape)
            if not strength[i, k]:
                return [], False
            strong = strong and fundamental[i, k] >= 1000
            a, b = int(u[i, k]), int(v[i, k])
            dx = dy = 0.
            if 0 < i < len(u)-1 and score[i, k] >= max(score[i-1, k], score[i+1, k]):
                dx = _subpixel(score[i-1:i+2, k])
            if 0 < k < u.shape[1]-1 and score[i, k] >= max(score[i, k-1], score[i, k+1]):
                dy = _subpixel(score[i, k-1:k+2])
            phase = np.angle([ax[i, k], ay[i, k]])/(2*np.pi)-np.asarray([dx+dy, dx-dy])/8
            candidates.append(((a+dx)/4, (b+dy)/4, *map(float, phase)))
            if avoid_alias:
                for sign in (1, -1):
                    dist = ((u-sign*a+32) % 64-32)**2 + ((v-sign*b+32) % 64-32)**2
                    strength[dist < 16] = 0
            for multiple in (.5, 1, 2, 3):
                x = (a*multiple+1024) % 2048-1024
                y = (b*multiple+1024) % 2048-1024
                radius = 16 if multiple == 1 else 8
                strength[(u-abs(x))**2+(v-y*np.sign(x))**2 < radius**2] = 0
        return candidates, strong

    candidates, strong = choose(strength, weak)
    if not candidates:
        return [], False
    grids = _refine(qx, qy, candidates, allow_coarse=strong)
    if not grids and not weak and _same_harmonic(candidates, .5):
        # A bright fundamental and its mirror can hide a second, weaker
        # lattice. Require joint evidence in all three low harmonics and
        # exclude aliases before trying to unwrap the two phases again.
        balanced = (fundamental*second*third)**.333*corr**.5
        candidates, _ = choose(balanced, True)
        if not candidates:
            return [], False
        grids = _refine(qx, qy, candidates)
        weak = True
    if weak:
        for g in grids:
            for comp in (0, 1):
                phases = g[2+comp]+np.arange(-16, 16)/32
                values = np.zeros(32)
                for j in range(1, 5):
                    x, y = int(np.rint(4*j*g[0])), int(np.rint(4*j*g[1]))
                    peak = (spectra[0][(1024+y) % 2048, (1024+x) % 2048] if comp == 0 else
                            spectra[1][(1024+x) % 2048, (1024-y) % 2048])
                    center = (x/4-j*g[0] + (-1)**comp*(y/4-j*g[1]))*.5
                    values += np.real(peak*np.exp(2j*np.pi*(center-j*phases)))
                g[2+comp] = float(phases[np.argmax(values)])
    return grids, bool(weak)


def _fundamental(raw, grids):
    """Recheck both primary frequencies independently of harmonic ranking."""
    axis = np.arange(512, dtype=np.float32)/512
    res_x, res_y = (_response(raw, k) for k in (1, 0))
    rows = []
    for x, y, _, _ in grids:
        u = x+np.arange(-8, 9)/8
        v = y+np.arange(-8, 9)/8
        h = np.exp(-2j*np.pi*u[:, None]*axis)
        k = np.exp(-2j*np.pi*v[:, None]*axis)
        fx = h @ res_x.T @ k.T
        fy = h @ res_y @ k.T.conj()
        strength = np.sqrt(abs(fx)*abs(fy))
        i, j = np.unravel_index(strength.argmax(), strength.shape)
        if i in (0, 16) or j in (0, 16) or strength[i, j] < 1000.:
            return []
        du = _subpixel(strength[i-1:i+2, j])/8
        dv = _subpixel(strength[i, j-1:j+2])/8
        t = np.angle([fx[i, j], fy[i, j]])/(2.*np.pi)
        t -= np.array([du+dv, du-dv])*.5
        rows.append([float(u[i]+du), float(v[j]+dv), *map(float, t)])
    return rows


def _retry(raw, grids, error):
    # A strong harmonic can pull a fundamental away from its own maximum.
    direct = _fundamental(raw, grids)
    if not direct:
        return None
    refined = _refine(*_harmonics(raw), direct)
    if not refined:
        return None
    _, rough = _solve(raw, refined, 100)
    if not rough < .9*error:
        return None
    delta, residual = _solve(raw, refined, 2100)
    if residual <= .29 and residual < .9*error:
        return refined, delta, residual
    return None


def _grid(g):
    """Bilinear sampler with OpenCV's rounded affine coordinates."""
    from scipy.sparse import csr_matrix
    a, b, tx, ty = g
    y, x = np.mgrid[:512, :512]
    u = (np.round(a*x*2)+np.round(b*y*2+tx*1024)+16)//32/32
    v = (np.round(-b*x*2)+np.round(a*y*2+ty*1024)+16)//32/32
    u -= np.floor(u.min())
    v -= np.floor(v.min())
    uu, vv = u.astype('i'), v.astype('i')
    fx, fy = (u-uu).astype('f'), (v-vv).astype('f')
    width = uu.max()+2
    idx = (vv*width+uu).ravel()[:, None]+np.int32([0, 1, width, width+1])
    weights = np.stack([(1-fx)*(1-fy), fx*(1-fy), (1-fx)*fy, fx*fy], axis=-1)
    return csr_matrix((weights.ravel(), idx.ravel(), np.arange(0, idx.size+1, 4, dtype='i')),
                      shape=(u.size, int(width*(vv.max()+2))))


def _solve(raw, grids, steps):
    """Conjugate gradients on the joint normal equations with column scaling."""
    from scipy.sparse import hstack
    a, b = map(_grid, grids)
    data = raw.astype('f').mean(2).ravel()
    mat = hstack((a, b), format='csr')
    transpose = mat.T.tocsr()
    scale = 1./np.sqrt(np.maximum(transpose@np.ones_like(data), .05))
    normal = (transpose@mat).tocsr()
    rhs = transpose@(2.*data)
    x = scale*rhs*.5

    def dot(v):
        return scale*(normal@(scale*v))

    residual = scale*rhs-dot(x)
    p = residual.copy()
    last = float(residual@residual)
    for _ in range(steps):
        q = dot(p)
        alpha = last/max(1.e-8, float(p@q))
        x += alpha*p
        residual -= alpha*q
        current = float(residual@residual)
        p = residual+(current/max(last, 1.e-8))*p
        last = current
    weights = x*scale
    left = a@weights[:a.shape[1]]
    right = b@weights[a.shape[1]:]
    return ((left-right)*.5).reshape(512, 512), float((data-(left+right)*.5).std())


def _fit_weak(raw, grids):
    # Choose uncertain phase offsets by short solves using only the observation.
    for shifts in (range(-16, 16, 4), range(-3, 4)):
        for grid in grids:
            for component in (2, 3):
                original = grid[component]
                losses = []
                for step in shifts:
                    grid[component] = original+step/32.
                    _, error = _solve(raw, grids, 30)
                    losses.append((error, step))
                grid[component] = original+min(losses)[1]/32.


def _single_fit(raw, grid):
    """Fit one source by itself, including the number of illuminated grid nodes."""
    matrix = _grid(grid)
    transpose = matrix.T.tocsr()
    data = raw.astype('f').mean(2).ravel()
    mass = transpose@np.ones_like(data)
    inverse = 1./np.maximum(mass, .05)
    rhs = transpose@data
    values = inverse*rhs
    normal = (transpose@matrix).tocsr()
    for _ in range(32):
        values += inverse*(rhs-normal@values)
    return float((matrix@values-data).std()), int(np.count_nonzero(mass))


def _independent(raw, grids, error):
    # A second grid can fit quantization noise, even in one exposure. Compare
    # residuals per remaining degree of freedom, approximating rank by the
    # number of source pixels contributing to the observation.
    fits = [_single_fit(raw, g) for g in grids]
    n = raw.shape[0]*raw.shape[1]
    available = n-sum(count for _, count in fits)
    if available <= 0:
        return False, fits
    supported = all(error*1.10 < loss*np.sqrt(available/(n-count)) for loss, count in fits)
    return supported, fits


def _stabilize(raw, grids, delta):
    """Damp excess fine contrast only when two sampling lattices are close."""
    a, b = np.asarray(grids)[:, :2]
    if np.linalg.norm(a-b) >= .10*min(np.linalg.norm(a), np.linalg.norm(b)):
        return delta

    def contrast(y):
        detail = cv2.GaussianBlur(y, (0, 0), .65)-cv2.GaussianBlur(y, (0, 0), 2.2)
        return float(detail[100:420, 100:420].std())

    # In the sum and difference of independent layers the expected fine
    # energy is similar. Near-singular fits can inflate only the difference.
    if contrast(delta) <= 1.35*contrast(raw.astype('f').mean(2)):
        return delta
    return cv2.GaussianBlur(delta, (0, 0), 1.)


def _pair(raw, delta):
    # Only the intensity difference was estimated. Preserve observed chroma.
    src = raw.astype('f')
    bound = np.minimum(src, 255.-src)
    change = np.rint(np.clip(delta[..., None], -bound, bound))
    return np.uint8(src+change), np.uint8(src-change)


def separate(raw, *, allow_similar=False):
    """Return two unordered hypotheses or abstain. Input must be an untouched crop."""
    _check(raw)
    grids, weak = _peaks(raw)
    if not grids:
        return (), dict(reason='no-independent-grids')
    if weak:
        _fit_weak(raw, grids)
    delta, error = _solve(raw, grids, 2100)
    info = dict(grids=grids, weak=weak, residual=error)
    if not weak and .29 < error <= .40:
        correction = _retry(raw, grids, error)
        if correction is not None:
            info['initial_residual'] = error
            grids, delta, error = correction
            info.update(grids=grids, residual=error)
    if not np.isfinite(error) or error > .29 or not np.isfinite(delta).all():
        return (), dict(info, reason='poor-fit')
    adjusted = _stabilize(raw, grids, delta)
    info["stabilized"] = adjusted is not delta
    pair = _pair(raw, adjusted)
    signatures = [(band(pic, (1.4, 7.)), band(pic, (3.5, 11.))) for pic in pair]
    if not separated(*signatures):
        if not allow_similar:
            return (), dict(info, reason='indistinct')
        info['similar'] = True
    supported, info['single_fits'] = _independent(raw, grids, error)
    if not supported:
        return (), dict(info, reason='one-grid-sufficient')
    return pair, info


def hypotheses(raw, *, local_colour=False, balance_shading=False):
    """Display one representative for two geometrically equivalent layers."""
    from portrait_layer_appearance import representatives
    pair, info = separate(raw, allow_similar=True)
    if not pair:
        return (), info
    indices, stats = representatives(pair, info['grids'])
    if info.get('similar') and len(indices) != 1:
        return (), dict(info, reason='indistinct', appearance=stats)
    info = dict(info, appearance=stats, retained_layers=[i+1 for i in indices])
    kept = tuple(pair[i] for i in indices)
    if balance_shading and len(kept) == 2:
        from portrait_layer_shading import balance
        kept = balance(raw, kept)
        info['balanced_shading'] = True
    if (local_colour or balance_shading) and len(kept) == 2:
        from portrait_layer_colour import distribute
        kept = distribute(raw, kept)
        info['local_colour'] = True
    return kept, info


def run(source, output, *, local_colour=False, balance_shading=False):
    """Write lossless representatives only if both layers are supported."""
    import hashlib
    import json
    cv2.setNumThreads(1)
    cv2.ipp.setUseIPP(False)
    if output.exists():
        raise FileExistsError(output)
    data = source.read_bytes()
    raw = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    _check(raw)
    pair, info = hypotheses(raw, local_colour=local_colour, balance_shading=balance_shading)
    info.update(input_sha256=hashlib.sha256(data).hexdigest(), candidates=[],
                assumption="two independently resampled frames averaged in byte space",
                estimated="intensity difference only, observed color shared")
    if info.get('local_colour'):
        info['estimated'] = "intensity and local colour differences, broad colour shared"
    output.mkdir(parents=True, exist_ok=False)
    for i, pic in enumerate(pair, 1):
        ok, buf = cv2.imencode('.png', pic)
        if not ok:
            raise ValueError('Cannot encode result')
        name = f'layer-{i}.png'
        with (output/name).open('xb') as file:
            file.write(buf.tobytes())
        fine = band(pic, (.65, 2.2))[180:399, 134:376]
        info["candidates"].append(dict(file=name, sha256=hashlib.sha256(buf).hexdigest(),
                                       local_detail=float(fine.std())))
    with (output/'result.json').open('x', encoding='utf8') as file:
        json.dump(info, file, indent=2, allow_nan=False)
    return info


if __name__ == '__main__':
    from argparse import ArgumentParser
    from pathlib import Path

    parser = ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Single 512x512 observation, no extra resizing')
    parser.add_argument('--output', required=True, type=Path, help='New directory for the pair and fit report')
    parser.add_argument('--local-colour', action='store_true',
                        help='Estimate colour differences only for two distinct layers')
    parser.add_argument('--balance-shading', action='store_true',
                        help='Redistribute broad shading before estimating local colour')
    args = parser.parse_args()
    result = run(args.source, args.output, local_colour=args.local_colour,
                 balance_shading=args.balance_shading)
    print(result.get('reason', f"{len(result['candidates'])} appearance(s)"))
