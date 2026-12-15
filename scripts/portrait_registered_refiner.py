"""Interpret registered detail proposals with the full-face generative prior."""
import cv2
import numpy as np

import portrait_joint_heads as joint
import portrait_registered_detail as detail
import portrait_regional_light as light
import portrait_screen_atlas as atlas
import portrait_shared_appearance as shared


def choose(pictures, costs, limit):
    """Prefer a well-registered view, then cover diverse local textures."""
    if not pictures:
        return []
    if len(pictures) != len(costs) or not 1 <= limit <= 10 or not np.isfinite(costs).all():
        raise ValueError("Invalid registered proposals or budget")
    signatures = []
    for pic in pictures:
        y = detail._gray(pic)
        band = cv2.GaussianBlur(y, (0, 0), 1.25)-cv2.GaussianBlur(y, (0, 0), 6.)
        parts = []
        for a, b, l, r in detail.REGIONS:
            v = cv2.resize(band[a:b, l:r], (40, 24), interpolation=cv2.INTER_AREA).ravel()
            parts.append(v/(np.linalg.norm(v)+1.e-5))
        signatures.append(np.concatenate(parts))
    z = np.stack(signatures)
    d = np.maximum(0., 1.-z@z.T/len(detail.REGIONS))
    np.fill_diagonal(d, 0.)
    current = np.ones(len(d), np.float32)
    indices = []
    for _ in range(min(limit, len(d))):
        after = np.minimum(d, current)
        loss = after.mean(1)+.4*after.max(1)+.30*np.array(costs)
        loss[current < .075] = np.inf
        if not np.isfinite(loss).any():
            break
        j = int(np.argmin(loss))
        indices.append(j)
        current = after[j]
    return indices


def refine(drafts, recipes, center, restore, *, limit=3):
    costs = [float(np.mean([entry[2] for entry in rc])) for rc in recipes]
    y, x = np.indices((512, 512), dtype=np.float32)
    dist = ((x-256.)/139.)**2+((y-296.)/120.)**2
    ramp = np.clip((1.36-dist)/.53, 0., 1.)
    window = (ramp*ramp*(3.-2.*ramp))[..., None]
    for i in choose(drafts, costs, limit):
        small = cv2.resize(drafts[i], (192, 192), interpolation=cv2.INTER_AREA)
        generated = restore(cv2.resize(small, (512, 512), interpolation=cv2.INTER_CUBIC))
        if generated.shape != center.shape or generated.dtype != np.uint8:
            raise ValueError("Expected aligned 512px BGR8 synthesis")
        image = generated*window+center*(1.-window)
        yield i, np.uint8(np.rint(np.clip(image, 0., 255.)))


def project(raw, drafts, recipes, center, restore, *, limit=3):
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    if not camera.contains(raw, center):
        raise ValueError("Inconsistent starting point")
    for j, pic in refine(drafts, recipes, center, restore, limit=limit):
        error = float(np.mean((np.float32(camera.forward(pic))-raw)**2)**.5)
        output = camera.project_smooth(raw, pic)
        if not camera.contains(raw, output):
            raise ArithmeticError("Inconsistent generator output")
        yield j, output, error


def expand(raw, existing, bank, infer, restore):
    pictures = {k: pic for k, pic, _ in existing}
    if len(pictures) != len(existing) or infer is None:
        raise ValueError("Expected unique keys and a landmark model")
    if not pictures:
        return []
    fixed = tuple(pictures)
    center = pictures[fixed[0]]
    views = list(light.conditions(raw))
    # Use a denser view of the screen for registration than the block tests.
    observed = cv2.resize(detail._gray(views[-1]), (64, 64), interpolation=cv2.INTER_AREA)
    rows = list(detail.drafts(observed, center, bank, count=10))
    if not rows:
        return []
    drafts, recipes = zip(*rows)
    baseline = shared.measure(raw, center)
    options = {}
    for i, image in refine(drafts, recipes, center, restore, limit=5):
        metrics = shared.measure(raw, image)
        if (not shared.supported(metrics) or metrics['mean'] < baseline['mean']-.06
                or metrics['correlation'] < baseline['correlation']-.08):
            continue
        key = 500+i
        if key in pictures:
            raise ValueError("Overlapping registered detail key")
        pictures[key] = image
        options[key] = (key, image, dict(metrics, joint=True))
    return atlas.select(pictures, fixed, options, infer, 4, {})
