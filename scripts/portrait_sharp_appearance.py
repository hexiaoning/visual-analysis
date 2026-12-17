"""Offline sharp appearance hypotheses with explicit input and duplicate checks."""
from itertools import combinations

import cv2
import numpy as np

import portrait_full_anchor as anchor
import portrait_full_shadows as shadows
import portrait_grid_views as grid
import portrait_opening as opening
import portrait_shared_appearance as shared
from portrait_appearance_screen import _visible_subset
from portrait_screen_hypotheses import _bytes, _check, blur
from portrait_shutter_detail import different
from portrait_shutter_recovery import prepare


def transfer(pic, prediction, radius):
    _check(pic)
    _check(prediction)
    registered = shared.register(pic, prediction)
    source = pic.astype(np.float32)
    aligned = registered.astype(np.float32)
    mean = blur(source, radius)
    light = blur(aligned, radius)
    # Compare contrast away from fine edges which are absent from the source.
    a = shared.luminance(blur(source, 3.)-mean)
    b = shared.luminance(blur(aligned, 3.)-light)
    gain = np.sqrt((blur(a*a, 11.)+12.)/(blur(b*b, 11.)+12.)).clip(.48, 1.3)
    return _bytes(mean+(aligned-light)*gain[..., None])


def proposals(raw, encode, decode):
    from portrait_generator_shapes import grid as controls

    _check(raw)
    clean = grid.filter_grid(raw)
    neutral = controls((), (0., 0., 0.))
    dark = shadows.dark(raw)
    x = blur(np.float32(clean), 1.8)
    y = shared.luminance(x)
    lift = np.sqrt(255.*y)
    smooth = blur(lift, 19.)
    exposed = _bytes((lift+.36*(137.-smooth))[..., None]+.22*(x-y[..., None]))
    muted = grid.prepare(clean)
    # The linear stretch tends to turn clipped eye sockets into flat black areas.
    conditions = [(80, exposed, False, 9.), (81, muted, False, 7.)]
    if not dark:
        conditions.extend([(82, prepare(clean), False, 16.), (83, muted, True, 9.)])
    pics = {}
    for i, pic, flip, radius in conditions:
        source = cv2.flip(pic, 1) if flip else pic
        prior = decode((*encode(source), neutral))
        result = transfer(clean, cv2.flip(prior, 1) if flip else prior, radius)
        if dark:
            a = result.astype('f')/255.
            light = shared.luminance(a)
            result = _bytes(255.*(.75*a+.25*light[..., None])**.78)
        pics[i] = result
    return pics


def acceptable(m):
    return (m['mean'] >= .90 and m['min'] >= .75 and m['correlation'] >= .90 and
            m['mid'] >= .60 and 1. <= m['pre_detail'] <= 7.5 and
            m['noise'] <= .56*m['pre_detail'])


def select(raw, pics, infer):
    """Prefer distinct pairs with an eye or mouth change stable at two scales."""
    records = anchor.measurements(raw, pics)
    good = {i: (i, pics[i], dict(m, condition='sharp-appearance')) for i, m in records.items()
            if acceptable(m)}
    if not good:
        return []

    def strength(i):
        m = records[i]
        return (m['correlation']+.5*m['min']+.3*m['mid']+.03*min(m['detail'], 5.)
                +.055*(i == 80))

    heights = {}
    pairs = []
    for i, j in combinations(sorted(good), 2):
        if len(_visible_subset([good[i], good[j]])) < 2:
            continue
        for k in (i, j):
            if k not in heights:
                heights[k] = opening.measure(pics[k], infer)
        fine = shared.distance(*(shared.band(pics[k], (.8, 4.)) for k in (i, j)))
        change = opening.change(heights[i], heights[j], fine)
        if different(pics[i], pics[j]) and different(pics[j], pics[i]):
            pairs.append((bool(change), strength(i)+strength(j), i, j, change))
    if not pairs:
        return [good[max(good, key=strength)]]
    _, _, i, j, change = max(pairs)
    for k in (i, j):
        good[k][2]['distinction'] = change or 'regional'
    return [good[k] for k in sorted((i, j), key=strength, reverse=True)]
