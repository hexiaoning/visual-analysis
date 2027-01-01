"""Transfer compatible face gradients into a fixed single-image estimate."""
import cv2
import numpy as np

from portrait_camera_979 import blur, pixels, project, proposals, ROI
from portrait_patch_972 import features, render
from portrait_retain_anchor import distinct_views
from portrait_branches import measured_features
from portrait_guided_phase import edge_strength


def gradient(x):
    return np.stack((np.diff(x, axis=1, append=x[:, -1:]),
                     np.diff(x, axis=0, append=x[-1:])), axis=-1)


def integrate(field, penalty=.04):
    """Screened Poisson solution with no flux across the image boundary."""
    if (field.ndim != 3 or field.shape[-1] != 2 or penalty <= 0
            or not np.isfinite(field).all() or not np.isfinite(penalty)):
        raise ValueError("Expected a finite 2D vector field and positive penalty")
    h, w = field.shape[:2]
    rhs = np.zeros((h, w), 'f')
    rhs[:, 1:] += field[:, :-1, 0]
    rhs[:, :-1] -= field[:, :-1, 0]
    rhs[1:] += field[:-1, :, 1]
    rhs[:-1] -= field[:-1, :, 1]
    eigen = lambda n: 4.*np.sin(np.arange(n)*np.pi/(2*n))**2
    denominator = penalty+eigen(h)[:, None]+eigen(w)
    return cv2.idct(cv2.dct(rhs)/denominator.astype('f'))


def transfer(source, anchor, decoded):
    """Only transfer slopes supported by the observation at a coarser scale."""
    def luma(p):
        return cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype('f')

    def dot(a, b):
        return blur((a*b).sum(2), 3.)

    x, a, p = map(luma, (source, anchor, decoded))
    u, v = gradient(blur(x, 1.6)), gradient(blur(p, 1.6))
    similarity = dot(u, v)/np.sqrt((dot(u, u)+.12)*(dot(v, v)+.12))
    confidence = np.clip((similarity-.35)/.55, 0., 1.)
    base, proposal = gradient(a), gradient(p)
    ratio = np.sqrt((dot(base, base)+1.)/(dot(proposal, proposal)+1.))
    target = proposal*np.minimum(1., 1.25*ratio)[..., None]
    delta = integrate((target-base)*confidence[..., None])
    return pixels(anchor.astype('f')+delta[..., None])


def assemble(source, clean, raw, net, detect):
    sigma, restored, _ = project(clean, raw)
    anchor = render(clean, net([features(clean)])[0][0])[1]
    mixed = [transfer(clean, anchor, q) for q in restored]
    bank = np.stack([source, anchor, *mixed, *restored])
    feat = measured_features(np.stack([clean, *bank[1:]]), np.ones((512, 512), 'f'))
    fit = feat@feat[0]
    edge = [float(edge_strength(q)) for q in bank]
    replay = [pixels(blur(q.astype('f'), sigma)) for q in bank]
    error = np.abs(np.stack(replay).astype('f')-clean)
    mae = error[(slice(None), *ROI)].mean((1, 2, 3))
    different = distinct_views(bank, clean)
    ids = [1]
    for j in np.argsort(mae[2:], kind='stable')+2:
        j = int(j)
        if (fit[j] >= .55 and edge[j] >= .9*edge[1] and mae[j] <= 1.25*mae[1]+.5
                and all(different(j, k) for k in ids) and detect(bank[j])):
            ids.append(j)
    return bank, replay, dict(ids=ids, sigma=sigma, mae=mae.tolist(),
                              edge=edge, fit=fit.tolist())


def candidates(source, models, net, detect):
    clean, raw = proposals(source, models)
    return assemble(source, clean, raw, net, detect)


def match_contrast(anchor, proposal):
    """Match local luminance band energy without copying anchor phase."""
    def layers(pic):
        x = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype('f')
        y, z = blur(x, 1.), blur(x, 2.5)
        return x-y, y-z

    value = proposal.astype('f')
    for ref, band in zip(layers(anchor), layers(proposal)):
        gain = np.sqrt((blur(ref*ref, 5.)+.1)/(blur(band*band, 5.)+.1))
        value += (band*(np.clip(gain, .35, 3.)-1.))[..., None]
    return pixels(value)