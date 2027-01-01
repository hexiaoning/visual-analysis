"""Match oriented edge spectra using only estimates from one observation."""
import cv2
import numpy as np

from portrait_register_1019 import correct
from portrait_phase_ensemble_1026 import local_detail, unsupported_texture
from portrait_reference_gate_1031 import filter_pool


def condition(target, source):
    """Match directional frequency energy with bounded local gain and phase mixing."""
    if (target.shape != (512, 512) or source.shape != target.shape
            or not np.isfinite([target, source]).all()):
        raise ValueError('Two finite 512px luminance planes required')
    if np.array_equal(target, source):
        return target.copy()
    def spectrum(pic):
        a = cv2.copyMakeBorder(pic.astype('f'), 32, 32, 32, 32, cv2.BORDER_REFLECT_101)
        blocks = np.lib.stride_tricks.sliding_window_view(a, (64, 64))[::32, ::32]
        means = blocks.mean((2, 3), keepdims=True)
        return np.fft.fft2((blocks-means)*win), means
    win = np.sqrt(np.outer(np.hanning(64), np.hanning(64))).astype('f')
    a, means = spectrum(target)
    b, _ = spectrum(source)
    def smooth(x):
        return sum(np.roll(x, shift, axis=axis) for shift in (-1, 1)
                   for axis in (-1, -2))*.125+x*.5
    p, q = [smooth(abs(v)**2) for v in (a, b)]
    floor = 64**2
    coherence = smooth((a*b.conj()).real)/np.sqrt((p+floor)*(q+floor))
    gain = np.clip(np.sqrt((q+floor)/(p+floor)), .85, 2.)
    f = np.fft.fftfreq(64)
    freq = np.hypot(f[:, None], f[None, :])
    blend = np.clip((freq-.03)/.11, 0., 1.)
    confidence = np.clip(.65+.5*coherence, .15, .95)
    hybrid = a+blend*(confidence*b+(1.-confidence)*gain*a-a)
    patches = (np.fft.ifft2(hybrid).real+means*win)*win
    out, weights = np.zeros((2, 576, 576), 'f')
    for i, j in np.ndindex(17, 17):
        sl = np.s_[32*i:32*i+64, 32*j:32*j+64]
        out[sl] += patches[i, j]
        weights[sl] += win*win
    return out[32:-32, 32:-32]/weights[32:-32, 32:-32]


def enhance(anchor, target):
    ref = correct(target, anchor)
    a, b = [cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype('f') for x in (target, ref)]
    delta = np.clip(condition(a, b)-a, -42., 42.)
    return np.clip(np.rint(target.astype('f')+delta[..., None]), 0., 255.).astype('uint8')


def infer(raw, anchor, slots, model, detect):
    if len(slots) != 4:
        raise ValueError('Four predicted phases required')
    pics = [anchor, *[enhance(anchor, p) for p in slots]]
    r = filter_pool(raw, pics, model, detect)
    detail = local_detail(anchor)
    ok = [j for j in range(1, 5) if r['good'][j]
          and r['det'][j] >= .32 and min(r['eye'][j], r['train'][j]) >= .55
          and np.all(local_detail(pics[j]) >= .9*detail)
          and unsupported_texture(anchor, pics[j]) <= 1.]
    ids = [0] if 0 in r['ids'] else []
    for j in sorted(ok, key=lambda j: -r['eye'][j]-r['train'][j]):
        if all(sorted((j, k)) in r['links'] for k in ids):
            ids.append(j)
    return pics, dict(r, ids=ids, eligible=ok)