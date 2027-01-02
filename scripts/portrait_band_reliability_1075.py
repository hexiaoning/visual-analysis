"""Estimate local sharp-frame power and its observable fraction from one blur."""
import cv2
import numpy as np


def bands(y):
    if y.shape != (512, 512) or y.dtype != np.uint8:
        raise ValueError("expected 512px grayscale")
    y = y.astype('f')
    stack = [y]+[cv2.GaussianBlur(y, (0, 0), s) for s in (1., 2.5, 6., 14.)]
    return [a-b for a, b in zip(stack, stack[1:])]


def pool(x):
    return cv2.resize(x, (16, 16), interpolation=cv2.INTER_AREA)


def features(layers):
    terms = []
    for a in layers:
        dx, dy = [cv2.Sobel(a, -1, i, 1-i, scale=.125) for i in (1, 0)]
        power = pool(a*a)
        anisotropy = np.hypot(pool(dx*dx-dy*dy), 2*pool(dx*dy))/(pool(dx*dx+dy*dy)+.02)
        terms.extend((np.log(power+.04), pool(abs(a))/np.sqrt(power+.04), anisotropy))
    z = np.stack(terms, axis=-1)
    return np.concatenate((z, cv2.GaussianBlur(z, (5, 5), 1.5), np.ones_like(z[..., :1])), -1)


def train(pairs):
    rows, labels = [], []
    for frames, support in pairs:
        if frames.shape != (5, 512, 512) or support.shape != frames.shape[1:]:
            raise ValueError("expected one observation and four sharp targets")
        keep = pool((support >= .999).astype('f')) >= .999
        keep[:4] = keep[14:] = False
        keep[:, :3] = keep[:, 13:] = False
        obs = bands(frames[0])
        rows.append(features(obs)[keep])
        refs = [bands(q) for q in frames[1:]]
        targets = []
        for k, x in enumerate(obs[:3]):
            power = np.mean([pool(r[k]**2) for r in refs], axis=0)
            cov = pool(x*np.mean([r[k] for r in refs], axis=0))
            targets.extend([np.log(power+.04), cov/np.sqrt((power+.04)*(pool(x*x)+.04))])
        labels.append(np.stack(targets, -1)[keep])
    if not rows or sum(map(len, rows)) < 50:
        raise ValueError("insufficient supported tiles")
    x, y = [np.concatenate(z).astype(float) for z in (rows, labels)]
    return np.linalg.solve(x.T@x+np.eye(x.shape[1])*2, x.T@y).astype('f')


def render(raw, prior, model, fraction, *, conserve=False):
    """Preserve measured phase and allocate remaining power to generated detail."""
    if not 0 <= fraction <= 1 or model.shape != (25, 6) or not np.isfinite(model).all():
        raise ValueError("invalid model or fraction")
    obs, generated = [bands(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)) for x in (raw, prior)]
    predictions = features(obs)@model
    def mean(x):
        return cv2.boxFilter(x, -1, (33, 33))
    def expand(x):
        return cv2.resize(x, (512, 512), interpolation=cv2.INTER_LINEAR)
    change = np.zeros_like(obs[0])
    for k, (x, y) in enumerate(zip(obs[:3], generated)):
        rms = expand(np.sqrt(np.maximum(0., np.exp(predictions[..., 2*k].clip(-4, 7))-.04)))
        share = expand(predictions[..., 2*k+1].clip(0, .98))
        power = mean(x*x)+.04
        residual = y-x*(mean(x*y)/power)
        # Keep the generated low-frequency shape, with bounded texture gain.
        if conserve:
            # Redirect unused variance to measured texture, without amplifying
            # extremely weak signals by more than the gain cap.
            share = np.sqrt(1-fraction**2*(1-share**2))
        measured = x*np.minimum(3. if conserve else 2., rms*share/np.sqrt(power))
        novel = residual*np.minimum(1.6, rms*np.sqrt(1-share**2)/np.sqrt(mean(residual**2)+.04))
        change += measured+(1. if conserve else fraction)*novel-y
    return np.rint(prior+change[..., None]).clip(0, 255).astype('uint8')