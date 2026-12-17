"""Limit the influence of a shared decoder where exposure motion is observable."""
import numpy as np
from portrait_shared_appearance import luminance
from portrait_screen_hypotheses import _bytes, blur, _check


def fuse(middle, other, detailed):
    """Keep the center state's edge locations. Transfer only fine contrast."""
    for image in (middle, other, detailed):
        _check(image)
    y, z, prior = (luminance(v) for v in (middle, other, detailed))
    # Moving features should not be replaced by detail copied from a different
    # instant. Estimate motion energy relative to the measured local contrast.
    band = blur(y, 1.)-blur(y, 6.)
    motion = blur((y-z)**2, 6.)
    power = blur(band*band, 6.)
    agreement = (power+4.)/(power+motion+4.)
    fine = prior-blur(prior, 1.8)
    seen = y-blur(y, 1.8)
    contribution = (.18+.30*agreement)*(fine-seen)
    return _bytes(middle.astype(np.float32)+(contribution+.26*seen+.14*band)[..., None])



def revise(raw, middle, other, detailed, existing):
    """When the only alternative looks similar, prefer a sharper measured outline."""
    import portrait_full_anchor as anchor
    import portrait_appearance_screen as screen
    if len(existing) != 1 or existing[0][0] not in (5, 6, 11, 12):
        return list(existing)
    candidate = fuse(middle, other, detailed)
    s = anchor.measurements(raw, {14: candidate})[14]
    before = existing[0][2]
    # A substitute should not cost substantial visible contrast or camera support.
    if (s['detail'] < .83*before['detail'] or s['pre_detail'] < .80*before['pre_detail']
            or s['noise'] > .60*s['pre_detail'] or s['correlation'] < max(.90, before['correlation']-.01)
            or s['mean'] < .90 or s['mid'] < .60 or s['min'] < .75):
        return list(existing)
    replacement = (14, candidate, s)
    if len(screen._visible_subset([*existing, replacement])) > 1:
        return list(existing)
    return [replacement]