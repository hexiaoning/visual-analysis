"""Render binocular gaze alternatives within generated eyelid contours."""
import cv2
import numpy as np


def bounds(loop, pupil):
    corners = loop[4]-loop[0]
    width = float(np.linalg.norm(corners))
    if not 26 < width < 80 or corners[0] < .7*width:
        return None
    axis = corners/width
    normal = np.array([-axis[1], axis[0]], 'f')
    pivot = (loop[0]+loop[4])*.5
    if np.linalg.norm(pupil-pivot) > .4*width:
        return None
    coords = (loop-pivot)@axis
    height = (loop-pivot)@normal
    if not 6 < height[6]-height[2] < 32:
        return None
    return pivot, axis, normal, width, coords, height


def adjust(image, loop, pupil, gaze, textured):
    frame = bounds(loop, pupil)
    if frame is None:
        return
    pivot, axis, normal, width, coords, height = frame
    u, v = map(int, np.rint(pivot))
    if not (66 <= u < 446 and 66 <= v < 446):
        return
    patch = image[v-64:v+65, u-64:u+65]
    y, x = np.indices(patch.shape[:2], dtype='f')-64
    x += u
    y += v
    local = np.stack([x, y], -1)-pivot
    a, b = local@axis, local@normal
    def curve(ids):
        xx, yy = coords[ids], height[ids]
        if np.any(np.diff(xx) <= 0):
            return None
        return cv2.GaussianBlur(np.interp(a, xx, yy).astype('f'), (0, 0), 1.35)
    top, bot = curve([0, 1, 2, 3, 4]), curve([0, 7, 6, 5, 4])
    if top is None or bot is None:
        return
    scale = width/54.
    iris_x, iris_y = (pupil-pivot)@axis, (pupil-pivot)@normal
    # Lift the upper eyelid along with upward gaze while retaining its contour.
    ex, ey, opening = gaze
    d = np.exp(-((a/(.42*width))**4+((b-top)/19.)**2))*opening*scale
    source = cv2.remap(patch, x-u+64+d*normal[0], y-v+64+d*normal[1],
                       cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype('f')
    active = (abs(a) < width*.5) & (b > top+1.) & (b < bot-1.)
    if active.sum() < 70:
        return
    # Estimate sclera color and iris shadow from the generated aperture only.
    colors = patch[active].astype('f')
    luminance = colors@np.array([.114, .587, .299], 'f')
    order = colors[np.argsort(luminance)]
    white = np.median(order[int(.83*len(order)):int(.96*len(order))], 0)
    dark = np.median(order[:max(1, len(order)//5)], 0)
    if white.mean()-dark.mean() < 13:
        return
    px = a-iris_x-scale*ex
    py = b+d-iris_y-scale*ey
    radius = 11.8*scale
    r = np.sqrt(px**2+py**2)
    # Use the generated iris texture when its source is inside the eyelids.
    tx = x-u+64+d*normal[0]-scale*(ex*axis[0]+ey*normal[0])
    ty = y-v+64+d*normal[1]-scale*(ex*axis[1]+ey*normal[1])
    tex = cv2.remap(patch, tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    visible = cv2.remap(active.astype('f'), tx, ty, cv2.INTER_LINEAR)
    pigment = dark+np.clip((r/radius-.45)*2, 0, 1)[..., None]*5.
    iris = pigment+(tex-pigment)*visible[..., None]
    edge = np.minimum(b+d-top, bot-b-d)
    shade = .74+.26*np.clip(edge/5, 0., 1.)
    white = white*shade[..., None]
    disk = np.clip((radius-r)/1.6+.5, 0., 1.)
    if textured:
        # Bound transferred highlights away from the iris core. The predicted
        # aperture can be displaced relative to the generated eyelid.
        iris = dark+.55*(np.clip(iris, dark-16., dark+18.)-dark)
        iris -= 8.*np.exp(-(r/(.4*radius))**2)[..., None]
        iris -= 7.*np.exp(-((r-radius+1.)/1.35)**2)[..., None]
        # Carry a small glint only if the generated iris contains a bright peak.
        region = active & ((a-iris_x)**2+(b-iris_y)**2 < (.62*radius)**2)
        if np.any(region):
            light = patch.mean(2)
            j, k = np.unravel_index(np.argmax(np.where(region, light, -1)), light.shape)
            peak = np.clip(light[j,k]-dark.mean()-16., 0., 105.)
            dist = (px-(a[j,k]-iris_x))**2+(py-(b[j,k]-iris_y))**2
            iris += peak*np.exp(-dist/2.8)[..., None]
        # Sclera is brightest centrally, shaded at the corners and upper lid.
        side = np.clip(abs(a)/(.48*width), 0., 1.)**2
        relief = (np.clip((b+d-top)/6., 0., 1.)-.55)*14.-18.*side
        white += relief[..., None]
        white += .35*(source-cv2.GaussianBlur(source,(0,0),1.2))
        disk = cv2.GaussianBlur(disk, (0, 0), .6)
    eye = white+(iris-white)*disk[..., None]
    alpha = np.clip((edge-.15)/1.65, 0., 1.)*np.clip((width*.5-abs(a))/5., 0., 1.)
    mix = source+(eye-source)*alpha[..., None]
    patch[:] = np.clip(np.rint(mix), 0, 255).astype('uint8')


def generate(prior, landmarks, support, *, textured=True):
    if (prior.shape != (512, 512, 3) or prior.dtype != np.uint8 or
            landmarks.shape != (2, 98, 2) or not np.isfinite(landmarks).all()
            or support.shape != prior.shape[:2] or not np.isfinite(support).all()):
        raise ValueError("expected aligned generated portrait, two WFLW fits and support")
    points = landmarks.mean(0).astype('f')
    views = []
    for gaze in ((0, -8, 4), (0, -12, 5), (-7, -8, 3), (7, -8, 3),
                 (0, 5, -2), (-8, 0, 0), (8, 0, 0)):
        if textured:
            gaze = (gaze[0]*.85, gaze[1]*.68, gaze[2]*.75)
        out = prior.copy()
        for j, start in enumerate((60, 68)):
            ids = [*range(start, start+8), 96+j]
            if np.linalg.norm(landmarks[0, ids]-landmarks[1, ids], axis=1).max() <= 5.:
                adjust(out, points[start:start+8], points[96+j], gaze, textured)
        out[support < .999] = prior[support < .999]
        views.append(out)
    return np.stack(views)



def binocular(prior, candidate, landmarks):
    """Reject unilateral or negligible edits before offering a gaze pair."""
    if (candidate.shape != (512, 512, 3) or prior.shape != candidate.shape or
            landmarks.shape != (2, 98, 2) or not np.isfinite(landmarks).all()):
        raise ValueError("invalid binocular comparison")
    diff = np.mean(abs(candidate.astype('f')-prior.astype('f')), axis=2)
    for i in (60, 68):
        x, y = np.rint(landmarks[:, i:i+8].mean((0, 1))).astype(int)
        if not (32 <= x < 480 and 20 <= y < 492):
            return False
        if np.count_nonzero(diff[y-20:y+20, x-32:x+32] >= 8.) < 48:
            return False
    return True