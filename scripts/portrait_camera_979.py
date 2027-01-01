"""Generate face hypotheses with two local priors and a shared camera fit."""
import cv2
import numpy as np

from portrait_contour_969 import screen_route
from portrait_retain_anchor import distinct_views
from portrait_branches import measured_features
from portrait_guided_phase import edge_strength


ROI = np.s_[176:413, 128:384]


def pixels(x):
    return np.clip(np.rint(x), 0, 255).astype('uint8')


def blur(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


def condition(x, soft):
    """Suppress small periodic edges and lift shadows before decoding."""
    y = blur(x.astype('f'), 2.2 if soft else .85)
    luma = cv2.cvtColor(y, cv2.COLOR_BGR2GRAY)
    median = float(np.median(luma[ROI]))
    gamma = np.clip(np.log(.52)/np.log(np.clip(median/255, .03, .97)), .55, 1.2)
    gain = ((luma+4.)/259.)**(gamma-1.)
    return pixels(y*gain[..., None])


def proposals(source, models):
    if source.shape != (512, 512, 3) or source.dtype != np.uint8 or len(models) != 2:
        raise ValueError("Expected BGR face and two local decoders")
    clean, _, _ = screen_route(source)
    result = []
    for soft in (False, True):
        z = condition(clean, soft)
        for render in models:
            q = render(cv2.flip(z, 1) if soft else z)
            if soft:
                q = cv2.flip(q, 1)
            result.append(q)
    return clean, np.stack(result)


def camera(clean, raw):
    """Fit one blur width to all decoders after coarse photometric correction."""
    x = clean.astype('f')
    if raw.shape != (4, 512, 512, 3) or raw.dtype != np.uint8:
        raise ValueError("Expected four decoded faces")
    corrected = [p+blur(x-p, 12.) for p in raw.astype('f')]
    widths = (1., 1.5, 2.25, 3.5, 5., 7.)
    costs = []
    for sigma in widths:
        costs.append(np.median([np.mean(np.abs((blur(p, sigma)-x)[ROI]))
                                for p in corrected]))
    return widths[int(np.argmin(costs))], corrected


def project(clean, raw):
    sigma, corrected = camera(clean, raw)
    x = clean.astype('f')
    pics, replay = [], []
    for p in corrected:
        # The adjoint of the symmetric blur returns only errors observable
        # at this camera resolution. Keep decoder detail above its bandwidth.
        for _ in range(3):
            p += .85*blur(np.clip(x-blur(p, sigma), -32., 32.), sigma)
            p = p.clip(0, 255)
        pic = pixels(p)
        pics.append(pic)
        replay.append(pixels(blur(pic.astype('f'), sigma)))
    return sigma, np.stack(pics), np.stack(replay)


def select(clean, pics, replay, face_scores):
    face_scores = np.asarray(face_scores, float)
    if (face_scores.shape != (4,) or not np.isfinite(face_scores).all()
            or (face_scores < 0).any() or (face_scores > 1).any()):
        raise ValueError('Invalid face detections')
    bank = np.stack([clean, *pics])
    g = measured_features(bank, np.ones((512, 512), 'f'))
    fit = g@g[0]
    edge = [float(edge_strength(p)) for p in bank]
    err = np.mean(np.abs(replay[:, 176:413, 128:384].astype('f')-clean[ROI]), axis=(1, 2, 3))
    distinct = distinct_views(bank, clean)
    ids = []
    valid = (face_scores >= .32) & (fit[1:] >= .55) & (np.asarray(edge[1:]) >= edge[0])
    best = min(err[valid], default=np.inf)
    for k in np.argsort(err, kind='stable'):
        j = int(k)+1
        if (valid[k] and err[k] <= 1.25*best+.5
                and all(distinct(j, i) for i in ids)):
            ids.append(j)
    return dict(ids=ids, detection=face_scores.tolist(), fit=fit.tolist(), edge=edge, mae=err.tolist())


def candidates(source, models, model_dir):
    from restore_portrait_set import _alignment

    clean, raw = proposals(source, models)
    sigma, pics, replay = project(clean, raw)
    detections = [_alignment(p, model_dir) for p in pics]
    scores = [d[1] if d is not None else 0. for d in detections]
    return pics, replay, dict(sigma=sigma, **select(clean, pics, replay, scores))


def display_balance(image):
    """Optional viewing correction only. Scores and replay use unmodified images."""
    if image.shape != (512, 512, 3) or image.dtype != np.uint8:
        raise ValueError("Expected a BGR portrait")
    x = image.astype('f')
    y = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)[..., None]
    median = float(np.median(y[ROI]))
    darkness = np.clip((112.-median)/55., 0., 1.)
    if not darkness:
        return image.copy()
    red = float(np.median(x[ROI][:, :, 2]-y[ROI][:, :, 0]))
    saturation = 1.-darkness*np.clip(red/65., 0., .8)
    lift = 255.*np.power(y/255., 1.-.52*darkness)
    return pixels(lift+saturation*(x-y))


def offline_runner(model_dir, prefer_gpu=True):
    """Reuse offline sessions across images. Each decoder has a CPU fallback."""
    from restore_portrait_set import MODELS, restoration_runner

    models = [restoration_runner(model_dir/MODELS[key], prefer_gpu)
              for key in ('gfpgan', 'pcflow')]

    def run(source):
        pics, replay, metrics = candidates(source, models, model_dir)
        indices = [k-1 for k in metrics['ids']]
        return pics[indices], replay[indices], metrics

    return run


def limit_detail(clean, pics):
    """Limit generated contrast relative to the local contrast of the observation."""
    x = clean.astype('f')
    def energy(z):
        residual = cv2.cvtColor(z-blur(z, 2.), cv2.COLOR_BGR2GRAY)
        return np.sqrt(blur(residual**2, 6.)+1.)[..., None]

    budget = 1.5*energy(x)
    limited = []
    for q in pics.astype('f'):
        gain = np.minimum(1., budget/energy(q))
        limited.append(pixels(x+gain*(q-x)))
    return np.stack(limited)