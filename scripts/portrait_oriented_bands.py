"""Orientation-selective skin residuals and visibility-gated iris motion."""
import cv2
import numpy as np

import portrait_appearance_bands as base
from portrait_phase_correction import project_face
from portrait_preimage import BlockMeanCamera

LABELS = base.LABELS


def _tangent(field, width):
    # Integrate along the local tangent instead of blurring across ridges.
    smooth = base._blur(field, 1.25)
    u = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)
    v = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    a = base._blur(u*u-v*v, 3.)
    b = base._blur(2*u*v, 3.)
    c = base._blur(u*u+v*v, 3.)
    coherence = np.clip(np.hypot(a, b)/(c+1.), 0., 1.)
    angle = .5*np.arctan2(b, a)
    dx, dy = -np.sin(angle), np.cos(angle)
    y, x = np.indices(field.shape, dtype='f')
    filtered = field.copy()
    for distance in np.linspace(-width, width, 7, dtype='f'):
        filtered += cv2.remap(field, x+distance*dx, y+distance*dy, None,
                              cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return (filtered/8.)*(.22+.78*coherence), coherence


def prepare(model):
    """Compile once. Disfavor spots, edges from frames, and vertical hair."""
    masks = base._areas()
    result, quality = [], []
    for band in model['bands']:
        field, coherence = _tangent(band, 4.)
        smooth = base._blur(field, 1.25)
        dx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)
        dy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
        direction = base._blur(dy*dy, 5.)/(1.+base._blur(dx*dx+dy*dy, 5.))
        field *= 1.-masks[0]*(1.-direction)
        score = (masks*coherence*abs(field)).sum((1, 2))/masks.sum((1, 2))
        result.append(field)
        quality.append(score)
    return dict(model, oriented=np.stack(result), quality=np.stack(quality))


def _clear(patch, points):
    """Check dark iris support on both sides before allowing any gaze change."""
    if patch.shape != (272, 256) or not np.isfinite(patch).all():
        raise ValueError('Invalid normalized face patch')
    eyes, u, v, scale = base.shape.frame(points)
    for j, cx in enumerate((64, 192)):
        loop = points[60+8*j:68+8*j]
        x, y = (points[96+j]-eyes[j])@np.stack([u, v], axis=1)/scale
        if abs(x) > 8. or abs(y) > 5. or np.ptp(loop@v)/scale < 11.:
            return False
        # Sample just above and below the pupil center to limit catchlights.
        center = int(round(112+y))
        col = int(round(cx+x))
        strip = patch[center-3:center+4, col-15:col+16]
        dark = np.percentile(strip[:, 12:19], 40)
        if min(np.median(strip[:, :6]), np.median(strip[:, -6:])) < dark+14:
            return False
    return True


def _layers(gray, patch, model):
    masks = base._areas()
    high = gray-base._blur(gray, 2.)
    cut = np.sqrt(base._blur(high**2, 4.))
    local = base._soft((14.-cut)/10.)
    # Hair is often smooth inside and dark at the hairline. Gate by local
    # illumination as well as by the edge signal in the existing candidate.
    level = base._blur(gray, 6.)
    skin = np.percentile(level[80:170, 84:172], 65)
    local *= base._soft((level-.33*skin)/(.37*skin+1.))
    local *= base._soft((254.-level)/19.)
    fields = np.zeros((2, *gray.shape), 'f')
    regions = []
    for j, target in enumerate(base._coarse(patch)):
        train = model['desc'+str(j)][model['marked']]
        gap = ((train-target)**2).mean((1, 2))
        q = model['quality'][:, j]
        ranking = np.argsort(.5*gap-q/(q.max()+.01), kind='stable')
        ids = ranking[:2]
        regions.append(model['marked'][ids].tolist())
        for row, idx in enumerate(ids):
            field = model['oriented'][idx]
            power = np.sqrt(np.sum(masks[j]*field**2)/masks[j].sum())
            target_level = (6.5, 6., 3.8)[j]*(1. if row == 0 else 1.20)
            scaled = field*min(2.25, target_level/max(.5, power))
            # Avoid hard horizontal start/stop boundaries under the brows.
            fields[row] += masks[j]*np.clip(scaled, -25., 21.)
    return fields*local, regions


def variants(raw, parents, model, infer):
    if (np.shape(raw) != (32, 32, 3) or len(parents) != 5 or
            not all(BlockMeanCamera(16).contains(raw, p) for p in parents)):
        raise ValueError('Expected five aligned parents with identical RGB8 replay')
    anchor = parents[0]
    points = base.shape.locate(anchor, infer)
    coarse = cv2.resize(cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY), (512, 512),
                        interpolation=cv2.INTER_CUBIC)
    patch = base._patch(coarse, points)
    gray = base._patch(cv2.cvtColor(anchor, cv2.COLOR_BGR2GRAY), points)
    fields, selected = _layers(gray, patch, model)
    changes = [cv2.warpAffine(f, base._frame(points), (512, 512)) for f in fields]
    clear = _clear(gray, points)
    nearest = np.argsort(((model['desc1']-base._coarse(patch)[1])**2).mean((1, 2)))[:32]
    shifts = np.quantile(model['gaze'][nearest], [.08, .92])-base._gaze(points)
    shifts = np.clip(shifts, -4., 4.) if clear else np.zeros(2)
    for parent, layer, eye in ((0, 0, None), (0, 1, None), (0, None, 0), (0, None, 1),
                               (0, 0, 0), (0, 1, 1), (1, 0, None), (2, 1, None)):
        pic = parents[parent]
        if eye is not None and shifts[eye]:
            pic = base._eyes(pic, points, shifts[eye])
        if layer is not None:
            pic = np.clip(np.rint(pic+changes[layer][..., None]), 0, 255).astype('u1')
        yield project_face(raw, anchor, pic), dict(config=(parent, layer, eye), clear=clear,
                                                   shifts=shifts.tolist(), regions=selected)


def predict(raw, bank, upsample, decode, model, infer):
    parents = list(base.aperture.predict(raw, bank, upsample, decode))
    pics = parents+[q for q, _ in variants(raw, parents, model, infer)]
    return [(LABELS[i], pics[i]) for i in base.select(pics, infer)['ids']]
