"""Study conditional eye and lip detail under an exact thumbnail camera."""
import cv2
import numpy as np

from portrait_feature_fidelity_1051 import camera_for
from portrait_sensor_consistency_1133 import gray, byte, smooth

# The atlas covers rows 128:448, columns 96:416 of aligned training images.
REGIONS = ((160, 104, 120, 37), (160, 244, 80, 35))


def _descriptor(x, area):
    u, v, w, h = area
    patch = x[:, (v-h)//8:(v+h)//8+1, (u-w)//8:(u+w)//8+1]
    t = patch.reshape(len(x), -1).astype('f')
    t -= t.mean(1, keepdims=True)
    return t / np.sqrt(25.+(t*t).mean(1, keepdims=True))


def _grid(batch, scale):
    n = 320//scale
    lo = batch.reshape(len(batch), n, scale, n, scale).mean((2, 4), dtype='f')
    if n != 40:
        lo = np.stack([cv2.resize(x, (40, 40), interpolation=cv2.INTER_CUBIC)
                       for x in lo])
    return lo


def _register(source, target, scale):
    """Match only low-resolution structures and cap the adjustment to one cell."""
    a, b = [byte(smooth(x.astype('f'), scale*.38)) for x in (target, source)]
    flow = cv2.calcOpticalFlowFarneback(a, b, None, .5, 3, 41, 4, 7, 1.5, 0)
    flow = smooth(flow, 6.)
    flow *= np.minimum(1., scale/np.maximum(.1, np.linalg.norm(flow, axis=2, keepdims=True)))
    y, x = np.indices(source.shape, dtype='f')
    return cv2.remap(source.astype('f'), x+flow[..., 0], y+flow[..., 1],
                     cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)


class Atlas:
    def __init__(self, patches):
        if (patches.ndim != 3 or len(patches) < 8 or patches.shape[1:] != (320, 320)
                or patches.dtype != np.uint8):
            raise ValueError('expected aligned training crops')
        self.patches = patches
        self.codes = {}
        for scale in (8, 16):
            grid = _grid(patches, scale)
            self.codes[scale] = [_descriptor(grid, region) for region in REGIONS]

    def modes(self, obs):
        scale = camera_for(obs).scale
        y = gray(obs)[128//scale:448//scale, 96//scale:416//scale]
        grid = cv2.resize(y, (40, 40), interpolation=cv2.INTER_CUBIC)[None]
        choices = []
        for codes, region in zip(self.codes[scale], REGIONS):
            d = np.mean((codes-_descriptor(grid, region))**2, axis=1)
            shortlist = np.argsort(d, kind='stable')[:32]
            selected = [int(shortlist[0])]
            # Spread the remaining hypotheses within the neighborhood.
            for _ in range(2):
                gap = np.min([np.mean((codes[shortlist]-codes[j])**2, axis=1)
                              for j in selected], axis=0)
                score = gap-.75*d[shortlist]
                score[np.isin(shortlist, selected)] = -np.inf
                selected.append(int(shortlist[score.argmax()]))
            choices.append(selected)
        return np.array(choices).T

    def generate(self, obs, prior):
        cam = camera_for(obs)
        if prior.shape != (512, 512, 3) or prior.dtype != np.uint8:
            raise ValueError('invalid portrait prior')
        modes = self.modes(obs)
        raw = cv2.resize(gray(obs), (512, 512), interpolation=cv2.INTER_CUBIC)
        roi = np.s_[128:448, 96:416]
        y, x = np.indices((320, 320), dtype='f')
        anchor = cam.project_smooth(obs, prior)
        p = gray(anchor)[roi]
        band = p-smooth(p, cam.scale*.46)
        strength = np.sqrt(smooth(band*band, 14.)+16.)
        bank = [anchor]
        for pair in modes:
            delta = np.zeros_like(p)
            for idx, (u, v, w, h) in zip(pair, REGIONS):
                source = _register(self.patches[idx], raw[roi], cam.scale)
                detail = source-smooth(source, cam.scale*.46)
                detail *= np.clip(strength/np.sqrt(smooth(detail*detail, 14.)+16.), .55, 1.55)
                mask = np.exp(-.5*(((x-u)/w)**6+((y-v)/h)**6))
                delta += mask*(detail-band)
            draft = anchor.copy()
            draft[roi] = byte(anchor[roi].astype('f')+.82*delta[..., None])
            bank.append(cam.project_smooth(obs, draft))
        return np.stack(bank), modes


def refine(obs, bank, render):
    """Re-render local variations before enforcing the common camera again."""
    cam = camera_for(obs)
    if bank.shape != (4, 512, 512, 3) or bank.dtype != np.uint8:
        raise ValueError('invalid proposals')
    if not all(cam.contains(obs, x) for x in bank):
        raise ValueError('inconsistent camera')
    views = [bank[0]]
    for x in bank[1:]:
        y = render(byte(smooth(x.astype('f'), 1.15)))
        views.append(cam.project_smooth(obs, y))
    return np.stack(views)


def ranked(report, size, clarity):
    """Use clarity only inside an existing single appearance group."""
    ids = report['ids']
    rows = report['rows']
    if len(clarity) != len(rows) or size not in (32, 64):
        raise ValueError('invalid quality values or grid')
    if len(ids) != 1 or report['links'] or size < 64:
        return ids
    candidates = {}
    for i, r in enumerate(rows):
        if (r['clear'] and r['detector'] >= .32 and min(r['eye'], r['train']) >= .55
                and np.isfinite([clarity[i], r['detector'], r['eye'], r['train']]).all()):
            candidates[i] = .5*(r['eye']+r['train'])
    if not candidates:
        return []
    best = max(candidates.values())
    ties = [j for j in candidates if candidates[j] >= best-.008]
    return [max(ties, key=lambda j: (clarity[j], candidates[j]))]