"""Explore additional expressions without using a second observation."""
import cv2
import numpy as np

import portrait_full_anchor as anchor
import portrait_full_shadows as shadows
import portrait_grid_views as grid
import portrait_opening as opening
import portrait_shared_appearance as shared
import portrait_sharp_appearance as sharp
from portrait_screen_hypotheses import _bytes, _check, blur
from portrait_shutter_detail import different


def conditions(clean):
    """Hold framing fixed while changing illumination and reflection."""
    _check(clean)
    x = blur(clean.astype('f'), 2.)
    y = shared.luminance(x)
    lo, hi = np.percentile(y[186:409, 144:368], [2, 98])
    level = np.clip((y-lo)/max(hi-lo, 20.), 0., 1.)
    for index, plane, mirror in ((186, 142.+.6*(y-blur(y, 26.)), False),
                                 (184, 75.+140.*level**.45, True)):
        src = _bytes(plane[..., None]+.14*(x-y[..., None]))
        transform = cv2.getRotationMatrix2D((255.5, 288.), 0., .90)
        if mirror:
            transform[0] = [-.90, 0., 255.5*1.90]
        yield index, src, transform


def warp(photo, transform):
    _check(photo)
    return cv2.warpAffine(photo, transform, (512, 512), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT101)


def render(clean, prior, dark):
    _check(prior)
    pic = sharp.transfer(clean, prior, 11.)
    if dark:
        a = pic.astype('f')/255.
        light = shared.luminance(a)
        pic = _bytes(255.*(.75*a+.25*light[..., None])**.78)
    return pic


def contrast(photo, signature, other, reference):
    if not different(photo, other) or not different(other, photo):
        return None
    fine = shared.distance(shared.band(photo, (.8, 4.)), shared.band(other, (.8, 4.)))
    return opening.change(signature, reference, fine)


def select(raw, rows, proposals, infer):
    """Keep prior outputs. Count only changes stable across both landmark scales."""
    _check(raw)
    chosen = list(rows)
    signatures = {}
    for i, p in proposals:
        if len(chosen) >= 4:
            break
        if any(j == i for j, _, _ in chosen):
            continue
        m = anchor.measurements(raw, {i: p})[i]
        if not sharp.acceptable(m):
            continue
        if chosen and m['detail'] < .90*np.median([v['detail'] for _, _, v in chosen]):
            continue
        height = opening.measure(p, infer)
        if height is None:
            continue
        changes = {}
        for j, q, _ in chosen:
            if j not in signatures:
                signatures[j] = opening.measure(q, infer)
            value = contrast(p, height, q, signatures[j])
            if not value:
                break
            changes[j] = value
        else:
            signatures[i] = height
            chosen.append((i, p, dict(m, condition='expression-view', changes=changes,
                                      openings=height.tolist())))
            if len(chosen) == 4:
                break
    return chosen


def supplement(raw, rows, encode, decode, infer):
    from portrait_generator_shapes import grid as controls

    _check(raw)
    if len(rows) >= 4:
        return rows
    clean = grid.filter_grid(raw)
    neutral = controls((), (0., 0., 0.))
    dark = shadows.dark(raw)

    def proposals():
        for i, source, transform in conditions(clean):
            if any(j == i for j, _, _ in rows):
                continue
            prior = decode((*encode(warp(source, transform)), neutral))
            yield i, render(clean, warp(prior, cv2.invertAffineTransform(transform)), dark)

    return select(raw, rows, proposals(), infer)
