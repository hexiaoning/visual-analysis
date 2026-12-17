"""Layered eye and lip hypotheses driven only by an aligned candidate."""
import cv2
import numpy as np

import portrait_joint_heads as joint
import portrait_shape_statistics as geometry


def _smooth(x):
    t = np.clip(x, 0., 1.)
    return t*t*(3.-2.*t)


def _support(x, inner, outer):
    return _smooth((outer-np.abs(x))/(outer-inner))


def _image(value):
    return np.uint8(np.rint(np.clip(value, 0., 255.)))


def _outline(points, origin, u, v, scale, a, top, bottom):
    """Interpolate each visible edge at source columns, preserving asymmetry."""
    def curve(indices):
        p = (points[indices]-origin)/scale
        x, y = p@u, p@v
        if np.any(np.diff(x) < .5):
            raise ValueError("Unreliable feature outline")
        # Smooth the outline in feature coordinates without rounding off the corners.
        positions = np.arange(-128, 129, dtype=np.float32)
        line = np.float32(np.interp(positions, x, y))[None]
        profile = cv2.GaussianBlur(line, (0, 0), 3.)[0]
        return np.float32(np.interp(a, positions, profile))

    return curve(top), curve(bottom)


def _coordinates(points):
    eyes, u, v, scale = geometry.frame(points)
    u, v, scale = np.float32(u), np.float32(v), float(scale)
    y, x = np.indices((512, 512), dtype=np.float32)

    def local(c):
        a, b = (x-float(c[0]))/scale, (y-float(c[1]))/scale
        return a*u[0]+b*u[1], a*v[0]+b*v[1]

    def grid(dx, dy):
        return np.float32(x+scale*(dx*u[0]+dy*v[0])), np.float32(y+scale*(dx*u[1]+dy*v[1]))

    return eyes, u, v, scale, local, grid


def _upper(points, frame, closure, lift):
    eyes, u, v, scale, local, _ = frame
    move = np.zeros((512, 512), np.float32)
    for j, eye in enumerate(eyes):
        start = 60+8*j
        x, y = local(eye)
        p = points[start:start+8]
        top, bottom = _outline(p, eye, u, v, scale, x, [0, 1, 2, 3, 4], [0, 7, 6, 5, 4])
        gap = np.clip(bottom-top, 0., 26.)
        # Eyelids slide over the iris. Keep the exposed part of the iris in place.
        visible = np.maximum(.75, (1.-closure)*gap)
        mid = (top+bottom)*.5+.11*closure*gap
        edge1, edge2 = mid-visible*.5, mid+visible*.5
        delta1, delta2 = edge1-top, edge2-bottom
        rise = _smooth((y-edge1+23.)/23.)
        fall = _smooth((edge2+20.-y)/20.)
        if closure < 0.:
            # Avoid a fold as the iris fills the slightly larger visible opening.
            below = np.clip((y-edge1)/visible, 0., 1.)
            above = 1.-below
        else:
            fade = np.minimum(2.5, visible*.5)
            above = 1.-_smooth((y-edge1)/fade)
            below = _smooth((y-edge2+fade)/fade)
        dy = -delta1*rise*above-delta2*fall*below
        move += dy*_smooth(gap/5.)*_support(x, 19., 34.)
        brow = points[33+9*j:42+9*j].mean(0)
        a, b = local(brow)
        space = ((p-brow)@v).min()/scale-1.
        if space > 5.:
            amount = np.clip(lift, -.40*space, 23.)
            slope = np.interp(b, [-75., -amount-4., -amount, space], [0., 1., 1., 0.])
            move += _support(a, 22., 56.)*np.float32(slope)*amount
    return cv2.GaussianBlur(move, (0, 0), 1.3)


def _lower(points, frame, width, arc, opening):
    _, u, v, scale, local, _ = frame
    origin = (points[90]+points[94])*.5
    x, y = local(origin)
    half = float((points[82]-points[76])@u)/scale*.5
    if not 23. <= half <= 95.:
        raise ValueError("Unreliable lip width")
    side = half*width
    taper = _support(x, side, side+35.)*_support(y, 22., 56.)
    dx = (1./width-1.)*np.clip(x, -side, side)*taper
    source = x/width
    top, bottom = _outline(points, origin, u, v, scale, source,
                           [88, 89, 90, 91, 92], [88, 95, 94, 93, 92])
    gap = np.clip(bottom-top, 0., 48.)
    # Keep the upper row at its original height. The area exposed below
    # that row is a separate layer, not a vertically stretched mouth.
    extra = opening*_support(source/half, .38, .84)
    curve = arc*(np.minimum(1., (x/side)**2)-.28)*taper
    y0 = y+curve
    high = -.37*extra
    low = .63*extra
    roof = top+high
    floor = bottom+low
    cut = bottom+high
    dy = np.where(y0 < cut, -high*_smooth((y0-roof+31.)/31.),
                  -low*_smooth((floor+43.-y0)/43.))
    weight = _smooth((y0-cut+1.)/2.)*_smooth((floor-y0+1.)/2.)*_smooth(extra/4.)
    return dx, curve+dy, weight, y0-cut, gap, source, extra


def _profiles(state):
    height, _, _, width, gap, _ = state
    if not 46. <= width <= 190.:
        raise ValueError('Unreliable lip orientation')
    spread = float(np.clip(8.+.55*gap, 7., 20.))
    # Large eye openings can admit both a blink and a relaxed lid.
    blink = .93 if height < 10. else .82
    narrow = max(.84, 1.-16./float(width))
    return (
        (-.18, 21., 1., .97, 8., spread, True),
        (.36, 2., 1., narrow, -8., .38*spread, False),
        (blink, -6., .86, .94, 6., .20*spread, False),
        (.06, -3., .93, .96, 6., spread, False),
        (.57, 8., 1.10, 1.09, 9., .68*spread, True),
        (-.10, 11., .87, narrow, 3., .80*spread, False),
        (blink, 1., 1., 1.08, -5., .44*spread, False),
        (-.16, -5., 1.10, 1., -6., .50*spread, True),
    )


def _render(center, points, frame, spec):
    closure, lift, width, lips, arc, opening, teeth = spec
    _, _, _, _, local, grid = frame
    eyes = _upper(points, frame, closure, lift)
    x, y = local(points[55:60].mean(0)*.6+points[54]*.4)
    nose = (1./width-1.)*np.clip(x, -36., 36.)*_support(x, 36., 65.)*_support(y, 10., 40.)
    dx, dy, mask, depth, gap, source, extra = _lower(points, frame, lips, arc, opening)

    def sample(a, b):
        return np.float32(cv2.remap(center, *grid(a, b), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))

    warped = sample(dx+nose, dy+eyes)
    # Use only the existing interior. Attenuate the recess under the lip.
    line = dy+extra-depth
    floor = sample(dx, line-np.minimum(gap*.43, 5.))
    floor = cv2.GaussianBlur(floor, (0, 0), 4.)
    ratio = np.clip(depth/np.maximum(1., extra), 0., 1.)
    interior = np.minimum(74., floor*.31)*(.68+.55*ratio)[..., None]
    interior[..., 2] += 10.*ratio
    if teeth:
        # Use a reflected strip only if the exposed upper band is bright and neutral.
        band = sample(dx+1.7, line
                      -np.minimum(gap*.70, np.maximum(3., depth*.73)))
        gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
        neutral = _smooth((65.-np.ptp(band, axis=2))/35.)*_smooth((gray-85.)/52.)
        amount = _smooth((depth-1.)/3.)*_smooth((gap-7.)/6.)*_support(source, 22., 46.)
        lower = np.float32(cv2.GaussianBlur(band, (0, 0), .8))*.84
        interior += (lower-interior)*(neutral*amount)[..., None]
    return _image(warped+(interior-warped)*mask[..., None])


def proposals(raw, center, cost, infer):
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    if (center.shape != (512, 512, 3) or center.dtype != np.uint8 or not camera.contains(raw, center)
            or not np.isfinite(cost) or cost < 0.):
        raise ValueError("Invalid source or replay cost")
    points = geometry.locate(center, infer)
    try:
        frame = _coordinates(points)
        specs = _profiles(geometry.measurements(points))
    except ValueError:
        return
    for j, spec in enumerate(specs):
        try:
            image = _render(center, points, frame, spec)
        except ValueError:
            return
        error = float(np.mean((np.float32(camera.forward(image))-raw)**2)**.5)
        if error**2 <= 2.*cost**2:
            projected = camera.project_smooth(raw, image)
            if not camera.contains(raw, projected):
                raise ArithmeticError("Invalid replay")
            yield projected, error, j
