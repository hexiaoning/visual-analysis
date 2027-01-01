"""Screen-photo hypotheses with geometry-only refinement from one face crop."""
import cv2
import numpy as np


def descreen(frame):
    """Attenuate narrow spectral peaks while keeping low facial frequencies."""
    if frame.shape != (512,512,3) or frame.dtype != np.uint8:
        raise ValueError("expected a 512px BGR8 crop")
    pad = cv2.copyMakeBorder(frame,64,64,64,64,cv2.BORDER_REFLECT).astype('f')
    w = np.ones(640,'f')
    w[:64] = np.sin(np.linspace(0,np.pi/2,64))**2
    w[-64:] = w[:64][::-1]
    window = np.outer(w,w)
    spec = np.fft.fft2(pad*window[...,None],axes=(0,1))
    power = np.log1p(np.linalg.norm(spec,axis=2)).astype('f')
    floor = cv2.GaussianBlur(power,(0,0),6.)
    freq = np.fft.fftfreq(640)
    r = np.hypot(freq[:,None],freq[None,:])
    attenuation = np.clip((r-.065)/.055,0,1)*np.clip((power-floor-.55)*1.8,0,4)
    result = np.fft.ifft2(spec*np.exp(-attenuation[...,None]),axes=(0,1)).real
    return np.rint(result[64:-64,64:-64]).clip(0,255).astype('uint8')


def probes(frame):
    clean = descreen(frame)
    for sigma, flip in [(1.6,False),(2.8,True),(4.,False)]:
        x = cv2.GaussianBlur(clean,(0,0),sigma)
        yield (cv2.flip(x,1) if flip else x), flip


def refine(observed, proposal):
    """Leave synthesized color and texture untouched by exact projection."""
    from portrait_phase_align_1059 import displaced
    from portrait_echo_1008 import fit
    crop = descreen(observed)
    small = cv2.resize(crop,(64,64),interpolation=cv2.INTER_AREA)
    stream = displaced(small, proposal)
    base, moved = next(stream), next(stream)
    records = [fit(observed,x) for x in (base,moved)]
    # Do not trade a worse eye replay for improved background agreement.
    use = all(records[1][k] >= records[0][k] for k in ('eye','train'))
    return (moved if use else base), dict(moved=use, before=records[0], after=records[1])


def lift(frame):
    """Reduce strong shadows without changing spatial coordinates."""
    x = descreen(frame).astype('f') / 255
    y = cv2.cvtColor(x,cv2.COLOR_BGR2GRAY)
    mid = np.median(y[192:384,128:384])
    gamma = np.clip(np.log(.48) / np.log(np.clip(mid,.03,.95)), .58, 1.)
    lifted = np.power(x, gamma)
    return np.rint(255*lifted).clip(0,255).astype('uint8')


def stable_subset(record, embeddings, sources, cutoff=.80):
    """Require a second similar decode under different preprocessing."""
    from portrait_exposure_replay_1038 import choose
    v = np.array(embeddings, dtype='d', copy=True)
    n = len(record['rows'])
    if (v.ndim != 2 or len(v) != n or len(sources) != n or not np.isfinite(v).all()
            or not 0 < cutoff <= 1 or np.any(np.linalg.norm(v,axis=1)<1.e-6)):
        raise ValueError('expected finite nonzero descriptor per prediction')
    v /= np.linalg.norm(v,axis=1,keepdims=True)
    similarity = v @ v.T
    scores, stability = [], []
    for i,row in enumerate(record['rows']):
        score = max((float(similarity[i,j]) for j in range(n)
                     if i != j and sources[i] == sources[j]), default=-1.)
        stability.append(score)
        valid = (score >= cutoff and row['clear'] and row['detector'] >= .32
                 and min(row['eye'],row['train']) >= .55)
        scores.append(row['eye']+row['train'] if valid else None)
    return choose(scores,record['links']), stability


def anchored(record, stability, frames, cutoff=.80):
    """Choose a supported anchor first. Do not drop it to maximize count."""
    if len(record['rows']) != len(frames) or len(stability) != len(frames):
        raise ValueError('mismatched scores')
    links = {tuple(edge) for edge in record['links']}
    scores = []
    for i, (row, stable, frame) in enumerate(zip(record['rows'], stability, frames)):
        if (not row['clear'] or stable < cutoff or row['detector'] < .32
                or min(row['eye'],row['train']) < .55):
            continue
        y = cv2.cvtColor(frame[192:384,128:384],cv2.COLOR_BGR2GRAY)
        clipped = np.mean((y < 25) | (y > 230))
        quality = row['eye'] + row['train'] + .2*row['detector'] - .5*clipped
        scores.append((i,quality))
    selected = []
    best = max((q for _,q in scores), default=0.)
    for i, quality in sorted(scores,key=lambda t:-t[1]):
        if quality < best-.05:
            break
        if all(tuple(sorted((i,j))) in links for j in selected):
            selected.append(i)
    return selected