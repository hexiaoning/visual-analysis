"""Check a moving endpoint against an entire exposure, not a static crop."""
import cv2
import numpy as np

import portrait_appearance_screen as screen
import portrait_full_anchor as anchor
import portrait_shared_appearance as shared
from portrait_full_difference import compare
from portrait_screen_alternatives import REGIONS
from portrait_screen_hypotheses import _bytes, _check, blur


def recover(endpoint, middle):
    """Use edge detail only if the registered central view supports it."""
    _check(endpoint)
    _check(middle)
    y = shared.luminance(endpoint)
    z = shared.luminance(shared.register(endpoint, middle))
    a, b = [blur(v, 2.)-blur(v, 8.) for v in (y, z)]
    aa, ab, bb = [blur(x, 6.) for x in (a*a, a*b, b*b)]
    support = np.clip(ab/np.sqrt((aa+1.)*(bb+1.)), 0., 1.)
    gain = np.clip(np.sqrt((aa+12.)/(bb+12.)), .85, 1.25)
    signal = blur(y, .65)-blur(y, 2.7)
    guided = (blur(z, .65)-blur(z, 2.7))*gain
    contrast = .30*signal+.70*support*(guided-signal)
    noise = y-blur(y, .65)
    return _bytes(endpoint.astype(np.float32)+(contrast-.16*noise)[..., None])



def displaced_similarity(raw, candidate, move):
    """Check mid-frequency edges at displacements fitted on coarser contours."""
    a, b = (shared.band(x, (2.5, 10.)) for x in (raw, candidate))
    scores = {}
    for name, (x, y, w, h) in REGIONS.items():
        _, dx, dy = move[name]
        src = a[y-h:y+h, x-w:x+w]
        target = b[y-h+dy:y+h+dy, x-w+dx:x+w+dx]
        if min(src.std(), target.std()) < .5:
            scores[name] = 0.
        else:
            scores[name] = float(cv2.matchTemplate(target, src, cv2.TM_CCOEFF_NORMED)[0, 0])
    return scores


def different(first, other):
    """Reject copies and simple translations even when unregistered edges move."""
    def visible(p):
        return len(screen._visible_subset([(0, first, None), (1, p, None)])) == 2

    if not visible(other) or not compare({0: first, 1: other})[0]:
        return False
    a, b = (shared.band(pic, (2.5, 10.)) for pic in (first, other))
    match = cv2.matchTemplate(b[164:423, 112:400], a[180:407, 128:384], cv2.TM_CCOEFF_NORMED)
    _, _, _, (x, y) = cv2.minMaxLoc(match)
    # This shift affects only the duplicate check. All inspected regions are
    # at least 16 pixels inside the image, so no border pixels can wrap in.
    return visible(np.roll(other, (16-y, 16-x), axis=(0, 1)))


def assess(raw, sequence, endpoint, proposal, original):
    from portrait_shutter_path import support, follows
    path = list(sequence)
    path[endpoint] = proposal
    joint, shifts = support(raw, path)
    if not follows(joint, shifts, endpoint) or min(joint.values()) < .90:
        return None
    matched = displaced_similarity(raw, proposal, shifts[endpoint])
    quality = float(np.mean(list(matched.values())))
    if min(matched.values()) < .70 or quality < .82:
        return None
    record = anchor.measurements(raw, {endpoint: proposal})[endpoint]
    if (record['noise'] > .60*record['pre_detail'] or record['correlation'] < .60
            or not max(.85, original*1.06) <= record['pre_detail'] <= max(7.5, original*1.8)):
        return None
    record.update(moving_regions=matched, moving_mean=quality, joint_regions=joint,
                  endpoint=endpoint, shifts=shifts[endpoint])
    return record


def finish(p, rendered):
    _check(p)
    _check(rendered)
    delta = shared.luminance(rendered)-shared.luminance(p)
    y = shared.luminance(p)
    # Limit model texture according to local edge energy, retaining fine lines.
    band = blur(y, 1.4)-blur(y, 5.)
    energy = blur(band*band, 6.)
    change = blur(delta*delta, 6.)
    amount = np.clip(np.sqrt((energy+2.)/(change+1.))*.62, .22, .92)
    return _bytes(p.astype(np.float32)+(amount*(delta-.55*blur(delta, 2.7)))[..., None])


def decoder(raw, path, device):
    import portrait_full_shadows as shadows
    import portrait_generator_shapes as generator
    import portrait_style_feedback as style
    from portrait_exposure_transfer_detail import transfer

    encode, decode, devices = style.split_runner(path, device, transform=generator.steer)
    neutral = generator.grid((), (0., 0., 0.))

    def refine(p):
        src = next(shadows.exposures(p)) if shadows.dark(raw) else p
        return transfer(p, decode((*encode(src), neutral)))

    return refine, devices


def supplement(raw, pictures, existing, refine):
    """Preserve all selected views. Only append distinct supported endpoints."""
    _check(raw)
    if len(pictures) != 4:
        raise ValueError('Expected four consecutive states')
    if not existing or len(existing) >= 4:
        return list(existing)
    original = float(shared.band(raw, (.65, 2.2))[180:399, 134:376].std())
    rows = list(existing)
    for end, center in ((0, 1), (3, 2)):
        if len(rows) == 4:
            break
        if any(j == end for j, _, _ in rows):
            continue
        image = recover(pictures[end], pictures[center])
        if not all(different(x, image) for _, x, _ in rows):
            continue
        # Only refine an endpoint supported by the trajectory before decoding.
        from portrait_shutter_path import support, follows
        path = list(pictures)
        path[end] = image
        joint, shifts = support(raw, path)
        if not follows(joint, shifts, end):
            continue
        detailed = refine(image)
        m = assess(raw, pictures, end, detailed, original)
        if m is None or m['moving_mean'] < .87:
            # Where mid-scale contours are uncertain, cap injected detail.
            detailed = finish(image, detailed)
            m = assess(raw, pictures, end, detailed, original)
        if m and all(different(x, detailed) for _, x, _ in rows):
            m['exposure'] = _bytes(np.average(
                [detailed if i == end else p for i, p in enumerate(pictures)],
                axis=0, weights=[1, 2, 2, 1]))
            rows.append((40+end, detailed, m))
    return rows
