"""Constrain decoded facial detail using the motion estimate and observation."""
import cv2
import numpy as np

import portrait_full_anchor as anchor
import portrait_shared_appearance as shared
from portrait_exposure_transfer_detail import transfer
from portrait_screen_hypotheses import _bytes, _check, blur


def prepare(raw):
    _check(raw)
    source = raw.astype(np.float32)
    lo, hi = np.percentile(shared.luminance(raw)[115:440, 85:427], [1, 98])
    gain = np.clip(190./max(hi-lo, 1.), 1., 2.8)
    return _bytes((source-lo)*gain+21.)


def runner(path, device):
    import openvino as ov
    from restore_portrait_set import restored_pixels

    if device not in ('CPU', 'GPU'):
        raise ValueError('Expected CPU or GPU')
    options = {'PERFORMANCE_HINT': 'LATENCY', 'INFERENCE_PRECISION_HINT': 'f32'}
    if device == 'CPU':
        options['INFERENCE_NUM_THREADS'] = 2
    net = ov.Core().compile_model(str(path), device, options)
    req = net.create_infer_request()

    def infer(photo):
        _check(photo)
        x = cv2.dnn.blobFromImage(photo, 1/127.5, mean=(127.5,)*3, swapRB=True)
        req.infer([x])
        return restored_pixels(req.get_output_tensor(0).data)

    return infer, net.get_property('EXECUTION_DEVICES')


REGION = np.s_[180:399, 134:376]


def uncertainty(raw, first, record):
    """Only revise a substantial correction that still fits the observation."""
    if record['correlation'] < .95 or record['mid'] >= .95:
        return None
    power = float(shared.band(first, (2.5, 10.))[REGION].std())
    delta = shared.luminance(first)-shared.luminance(raw)
    change = float(delta[REGION].std())/max(power, 1.)
    return change if change > .50 else None


def constrained(first, guide, change, sharpness):
    _check(first)
    _check(guide)
    if sharpness < 1.5 and change > .70:
        enhanced = transfer(first, guide)
        extra = shared.band(enhanced, (.65, 2.2))[REGION].std()
        if extra <= 2.*sharpness:
            return enhanced, 'registered'
    y = shared.luminance(first)
    z = shared.luminance(shared.register(first, guide))
    a = blur(y, 3.)-blur(y, 10.)
    b = blur(z, 3.)-blur(z, 10.)
    gain = np.clip(np.sqrt((blur(a*a, 9.)+8.)/(blur(b*b, 9.)+8.)), .26, 1.2)
    detail = gain*(z-blur(z, 2.))
    seen = y-blur(y, 2.)
    return _bytes(first.astype(np.float32)+(.65*detail-.3*seen)[..., None]), 'fine'


def revise(raw, rows, infer):
    """Preserve alternatives and skip modifications that collapse a pair."""
    from portrait_shutter_detail import different
    if not rows or rows[0][0] != 2:
        return list(rows)
    idx, first, record = rows[0]
    change = uncertainty(raw, first, record)
    if change is None:
        return list(rows)
    revised, mode = constrained(first, infer(prepare(first)), change, record['pre_detail'])
    m = anchor.measurements(raw, {idx: revised})[idx]
    if (m['mean'] < .9 or m['min'] < .75 or m['mid'] < .6 or m['correlation'] < .90
            or m['noise'] > .60*m['pre_detail']
            or not record['pre_detail'] <= m['pre_detail'] <= 2.*record['pre_detail']
            or not all(different(other, revised) for _, other, _ in rows[1:])):
        return list(rows)
    m.update(detail_source=mode, motion_change=change)
    return [(idx, revised, m), *rows[1:]]


def recover(raw, rows, path, devices, *, cpu=False):
    """Load the optional model only if there is uncertainty to resolve."""
    if not rows or rows[0][0] != 2 or uncertainty(raw, rows[0][1], rows[0][2]) is None:
        return rows, devices
    for device in (('CPU',) if cpu else ('GPU', 'CPU')):
        try:
            infer, hardware = runner(path, device)
            return revise(raw, rows, infer), [devices, hardware]
        except RuntimeError:
            if device == 'CPU':
                raise
