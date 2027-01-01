"""Share well-supported frequencies across reframed face proposals."""
import numpy as np

from portrait_camera_979 import ROI, pixels, blur
from portrait_drift_981 import bands
from portrait_reframe_982 import assemble as reframe, decode_views, pack, contrast
from portrait_branches import measured_features
from portrait_guided_phase import edge_strength
from portrait_retain_anchor import distinct_views


def combine(clean, views, preserve_modes, *, independent=False):
    if (views.shape != (4, 512, 512, 3) or views.dtype != np.uint8
            or clean.shape != views.shape[1:] or clean.dtype != np.uint8):
        raise ValueError("Expected four aligned views and a single input")
    output = np.stack([clean]*4).astype('f')
    signals = np.stack([bands(q) for q in views])
    for j, observed in enumerate(bands(clean)):
        changes = signals[:, j]-observed
        center = changes.mean(0)
        def pool(z):
            return blur(z, 3.+j)
        energy = np.stack([pool(z*z) for z in changes])
        common = pool(center*center)
        # Remove the self contribution to the energy of the mean.
        coherence = np.clip((4.*common-energy.mean(0))/(3.*energy.mean(0)+.1), 0., 1.)
        capacity = np.sqrt(pool(observed**2)+.25)*(1., .85, .65, .45)[j]
        gain = np.minimum(1., capacity/np.sqrt(energy+.01))
        if independent:
            update = gain*changes
        else:
            shared = center*np.minimum(1., capacity/np.sqrt(common+.01))
            # Only preserve unsupported displacements if whole faces were
            # distinct before sharing. Never infer motion from noise alone.
            keep = 1. if preserve_modes else .35
            update = coherence*shared+(1.-coherence)*keep*changes
        output += update[..., None]
    return pixels(output)


def assemble(clean, views, ratios, detect, *, independent=False, protect=False, adaptive=False):
    bank, original = reframe(clean, views, ratios, detect)
    multi = len(original['ids']) > 1
    if adaptive:
        independent, protect = not multi, multi
    fused = combine(clean, bank[1:], multi, independent=independent)
    pics = np.stack([clean, *fused])
    if protect:
        return guarded(bank, pics, original, detect)
    return assess(pics, original, detect)


def assess(pics, original, detect):
    clean = pics[0]
    descriptors = measured_features(pics, np.ones((512, 512), 'f'))
    fit = descriptors@descriptors[0]
    edge = np.array([float(edge_strength(q)) for q in pics])
    sigma = original['sigma']
    mae = np.array([np.mean(np.abs((blur(q.astype('f'), sigma)-clean)[ROI]))
                    for q in pics])
    strength = np.array([contrast(p) for p in pics])
    eligible = [j for j in original['eligible']
                if edge[j] >= .90*edge[0] and fit[j] >= .55 and detect(pics[j])]
    if eligible:
        best = min(mae[j] for j in eligible)
        typical = np.median(strength[eligible], axis=0)
        eligible = [j for j in eligible if mae[j] <= best*1.25+.5
                    and np.sum(strength[j] >= .80*typical) >= 3
                    and np.all(strength[j, :2] >= .75*typical[:2])]
    ids = pack(eligible, fit/(1.+mae), distinct_views(pics, clean))
    return pics, dict(ids=ids, original=original['ids'], eligible=eligible,
                      contrast=strength.tolist(), sigma=sigma, mae=mae.tolist(),
                      fit=fit.tolist(), edge=edge.tolist())


def retained_contrast(target, current):
    zones = [0, 1, 3]
    return bool(np.all(np.asarray(current)[zones] >= .9*np.asarray(target)[zones]))


def guarded(bank, fused, original, detect):
    """Back off when the retained set shrinks or either eye or mouth softens."""
    for strength in (1., .5, .25):
        proposal = fused if strength == 1. else pixels(
            (1.-strength)*bank.astype('f')+strength*fused)
        # Avoid rerunning detection on a set that cannot pass the contrast gate.
        possible = [i for i in original['eligible'] if retained_contrast(
            original['contrast'][i], contrast(proposal[i]))]
        if len(possible) < len(original['ids']):
            continue
        pics, trial = assess(proposal, dict(original, eligible=possible), detect)
        if len(trial['ids']) >= len(original['ids']):
            return pics, dict(trial, strength=strength)
    return bank, dict(original, original=original['ids'], strength=0.)


def candidates(source, decode, detect, ratios=(2.06339836, 1.28016067)):
    clean, views = decode_views(source, decode)
    pics, row = assemble(clean, views, ratios, detect, adaptive=True)
    return pics[row['ids']], row