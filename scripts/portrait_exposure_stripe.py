"""Correct a broad dim stripe only when many columns support one common attenuation."""
import cv2
import numpy as np

from portrait_screen_hypotheses import _bytes, _check, blur


def compensation(info):
    yy, xx = np.indices((512, 512), dtype='f')
    distance = yy+info['slope']*(xx-256.)-info['center']
    return np.exp(info['logdepth']*np.exp(-.5*(distance.astype(np.float64)/info['sigma'])**2))


def scan(p):
    """Estimate a stripe across the eye line. Reject local and boundary peaks."""
    _check(p)
    m = np.log(blur(np.max(p, axis=-1).astype('f'), 2.)+4.)
    yy, xx = np.indices(m.shape, dtype='f')
    records = []
    for tilt in (-.12, -.08, -.04, 0., .04, .08, .12):
        u = cv2.remap(m, xx, yy-tilt*(xx-256.), cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REFLECT_101)
        for width in (26, 38, 50):
            difference = (np.roll(u, width, 0)+np.roll(u, -width, 0))*.5-u
            line = np.median(difference[175:283, 32:480], axis=1)
            center = int(np.argmax(line))+175
            score = float(line[center-175])
            cells = difference[center-3:center+4, 32:480].reshape(7, 14, 32)
            support = int(np.sum(np.median(cells, axis=(0, 2)) > .25))
            records.append((score*min(1., support/12.), support, tilt, center, width))
    peak, n, t, c, w = max(records)
    if peak < .36 or n < 12 or not 175 < c < 282:
        return None
    u = cv2.remap(m, xx, yy-t*(xx-256.), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    x = np.arange(-w, w+1, dtype='f')
    src = u[c-w:c+w+1, 32:480]
    offset = .5*(src[0]+src[-1])-src+(src[-1]-src[0])*(x[:, None]/(2*w))
    line = np.maximum(0., np.median(offset, axis=1))
    shapes = np.exp(-.5*(x[None, :]/np.arange(6, 28, 2)[:, None])**2)
    shapes -= shapes[:, :1].copy()
    amp = np.clip((shapes@line)/(shapes*shapes).sum(1), 0., 1.)
    k = np.square(shapes*amp[:, None]-line).mean(1).argmin()
    info = dict(score=peak, blocks=n, slope=t, center=c, width=w,
                sigma=int(6+2*k), logdepth=float(amp[k]))
    a = p.astype('f')*compensation(info)[..., None]
    levels = np.percentile(a[165:405, 128:384], 90, axis=(0, 1))
    gain = np.clip(np.max(levels)/np.maximum(levels, 1.), 1., 2.)
    info.update(gain=gain.tolist(), white=float(max(80., np.max(levels))))
    return _bytes(215.*(a*gain/info['white'])**.82), info


def reapply(image, info):
    """Undo the tone curve and restore the measured attenuation before scoring."""
    _check(image)
    value = (image.astype('f')/215.)**(1./.82)
    return _bytes(value*info['white']/np.asarray(info['gain'])/compensation(info)[..., None])
