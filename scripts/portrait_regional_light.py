"""Offline single-photo experiment with localized, illumination-conditioned proposals."""
import argparse
import hashlib
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

import portrait_shared_appearance as m
import portrait_optical_detail as optical
import portrait_inverse_grid as grid
from portrait_screen_alternatives import luminance, register
from portrait_screen_hypotheses import _check, _bytes, blur, replay
from portrait_spectral_source import periodic
from portrait_local_detail import select_source


def conditions(raw):
    _check(raw)
    y = luminance(raw)
    z = blur(periodic(y), 2.7)
    roi = np.s_[205:390, 145:365]
    # Small bright streaks can result from reflections. Re-evaluate with
    # and without those peaks while retaining the original darkest contours.
    element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    opened = cv2.morphologyEx(z, cv2.MORPH_OPEN, element)
    residual = blur(np.maximum(0., z-opened-2.), 1.)
    median = float(np.median(z[roi]))
    span = max(16., float(np.std(z[roi])))
    chroma = blur(raw.astype('f')-y[..., None], 6.)
    cast = np.median(chroma[roi], axis=(0, 1))
    offset = np.float32([-19., -1., 16.])
    # Account for an additive veil near the eyes in just one view.
    # The other two retain the possibility that a bright line is real.
    rows = np.arange(512, dtype=np.float32)[:, None]
    eye_band = np.exp(-.5*((rows-239)/40.)**2)
    width = max(12., float(np.std(z[roi])))
    high = (z-blur(z, 17.))/width
    veil = eye_band*(np.maximum(high, 0.)*.98 + .12*np.minimum(high, 0.))
    level = (z-median)/width-veil
    value = 139.+np.tanh(.58*level)*45.+np.tanh(.85*(high-veil))*12.
    neutral = _bytes(value[..., None]+np.float32([-21., -1., 16.]))
    small = cv2.resize(neutral, (70, 70), interpolation=cv2.INTER_AREA)
    yield cv2.resize(blur(small, .45), (512, 512), interpolation=cv2.INTER_CUBIC)

    for cut, bias, side in ((.22, 146., 52), (1., 144., 84)):
        level = z-cut*residual
        diff = (level-median)/span
        field = (level-blur(level, 38.))/span
        mid = np.tanh(.49*diff)*43.+np.tanh(.82*field)*11.
        # Normalize severe colour casts without neutralizing the background.
        blend = np.clip((level+16.)/max(48., median+16.), 0., 1.)
        tint = (chroma-cast*blend[..., None])*.30 + offset*blend[..., None]
        target = _bytes((bias+mid)[...,None]+tint)
        small = cv2.resize(target, (side, side), interpolation=cv2.INTER_AREA)
        yield cv2.resize(blur(small, .55), (512, 512), interpolation=cv2.INTER_CUBIC)


def predictions(raw, predict):
    for j, pic in enumerate(conditions(raw)):
        if j == 1:
            out = cv2.flip(predict(cv2.flip(pic, 1)), 1)
        elif j == 2:
            # A mild change of crop can expose dependence on the network's
            # assumed landmark positions. Undo it before comparison.
            affine = cv2.getRotationMatrix2D((256., 300.), 0., .89)
            affine[0, 2] += 6.
            view = cv2.warpAffine(pic, affine, (512, 512), borderMode=cv2.BORDER_REFLECT_101)
            out = cv2.warpAffine(predict(view), cv2.invertAffineTransform(affine),
                                 (512, 512), borderMode=cv2.BORDER_REFLECT_101)
        else:
            out = predict(pic)
        _check(out)
        yield out


def present(base, aligned):
    """Preserve observed context outside a feathered inner face region."""
    y, x = np.indices((512, 512), dtype=np.float32)
    q = np.clip((1.27-np.hypot((x-257)/135, (y-300)/121))/.39, 0., 1.)
    window = (q*q*(3.-2.*q))[..., None]
    z = luminance(base)
    t = luminance(aligned)
    roi = np.s_[204:392, 145:365]
    mid = float(np.median(z[roi]))
    shift = np.clip(132.-mid, -10., 84.)
    light = blur(z, 12.)
    ct = np.clip(1.-shift/105., .16, 1.)
    color = base.astype(np.float32)-z[..., None]
    coat = np.clip((z+6.)/max(32., mid+6.), 0., 1.)[..., None]
    backdrop = z[..., None]+shift*np.sqrt(coat)+color*ct
    prior = aligned.astype(np.float32)-t[..., None]
    center = t-float(np.median(t[roi]))+mid+shift
    # Bring back broad shading and a share of the measured mid-band.
    delta = light+shift-blur(center, 12.)
    contour = blur(z, 3.)-light
    residual = center+.69*delta+.22*(contour-(blur(t, 3.)-blur(t, 12.)))
    chrome = prior*.6+blur(color, 4.)*.40*ct
    return _bytes(backdrop*(1.-window)+window*(residual[..., None]+chrome))


def _primary(raw, predict, inverse_grid):
    if predict is None:
        return None
    if not inverse_grid:
        return optical.propose(raw, predict)
    # Both paths use optical.condition(raw). Reuse only this crop's prediction.
    cached = None

    def once(image):
        nonlocal cached
        if cached is None:
            cached = predict(image)
        return cached

    source = grid.propose(raw, once)
    if source is None:
        return optical.propose(raw, once)
    pic, stats = source
    return pic, dict(stats, hybrid=True, optical=True)


def choose(raw, faces, *, predict=None, inverse_grid=False, landmarks=None, exposure=False, heads=None,
           reflected=False, all_heads=False, edges=None):
    """Return predictions supported by this input, with distinct facial detail."""
    _check(raw)
    if not 1 <= len(faces) <= 3:
        raise ValueError('Expected 1 to 3 predictions')
    base, usable = m._guidance(raw)
    pictures = {}
    records = {}
    sig = {}
    source = _primary(raw, predict, inverse_grid)
    if source is None and exposure and predict is not None:
        from portrait_exposure_prior import propose
        source = propose(raw, predict)
    if source is None:
        source = select_source(raw, base, usable, faces)
    if source is not None:
        pictures[-1], records[-1] = source
    for i, face in enumerate(faces):
        result = present(base, register(raw, face))
        stats = m.measure(raw, result)
        if not m.supported(stats):
            continue
        records[i] = stats
        pictures[i] = result
    for i, result in pictures.items():
        sig[i] = (m.band(result, (1.4, 7.)), m.band(result, (3.5, 11.)))
    distinct = {(i, j): m.separated(sig[i], sig[j]) for i, j in combinations(records, 2)}
    required = (-1,) if source is not None else ()
    keep = m.select(records, distinct, required)
    if landmarks is not None and len(keep) < len(records):
        from portrait_opening import extend
        keep = extend(pictures, sig, records, distinct, keep, landmarks)
    chosen = [(i, pictures[i], records[i]) for i in keep]
    if heads is not None and predict is not None:
        chosen.extend(extra_views(raw, base, chosen, heads, predict, reflected=reflected, all_heads=all_heads, edges=edges))
    return chosen


def extra_views(raw, base, chosen, heads, predict, *, reflected=False, all_heads=False, edges=None):
    """The block model sees a proxy. Recheck every final image against the original."""
    from portrait_joint_heads import high_resolution

    def signature(pic):
        return m.band(pic, (1.4, 7.)), m.band(pic, (3.5, 11.))

    seen = [signature(pic) for _, pic, _ in chosen]
    proxy = cv2.resize(next(conditions(raw)), (32, 32), interpolation=cv2.INTER_AREA)
    for index, face in high_resolution(proxy, heads, predict, reflected=reflected, all_heads=all_heads, edges=edges):
        pic = present(base, register(raw, face))
        stats = m.measure(raw, pic)
        if not m.supported(stats):
            continue
        sig = signature(pic)
        if all(m.separated(sig, other) for other in seen):
            seen.append(sig)
            yield 3+index, pic, dict(stats, joint=True)


def compose(crop, faces, *, predict=None, inverse_grid=False, landmarks=None, exposure=False, heads=None,
           reflected=False, all_heads=False, edges=None):
    tested = len(faces)

    def counted(image):
        nonlocal tested
        tested += 1
        return predict(image)

    result = choose(crop, faces, predict=counted if predict is not None else None,
                    inverse_grid=inverse_grid, landmarks=landmarks, exposure=exposure,
                    heads=heads, reflected=reflected, all_heads=all_heads, edges=edges)
    return format_rows(crop, result, tested)


def format_rows(crop, result, tested):
    from portrait_screen_sets import _picture
    rows = []
    for i, pic, stats in result:
        blurred, scores = replay(crop, pic)
        if stats.get('joint'):
            scores['joint'] = True
        if stats.get('exposure'):
            scores['exposure'] = True
        if 'grid_size' in stats:
            scores['grid_size'] = stats['grid_size']
        if 'opening' in stats:
            scores['opening'] = stats['opening']
        rows.append(dict(route=[i], hybrid=stats.get('hybrid', False),
                         optical=stats.get('optical', False), photo=_picture(pic), replay=_picture(blurred),
                         digest=hashlib.sha256(pic.tobytes()).hexdigest(),
                         support=stats['local'], mean=stats['mean'], **scores))
    return dict(raw=_picture(crop), rows=rows, tested=tested, shared=True)


def study(image, align, predict, *, inverse_grid=False, landmarks=None, exposure=False, heads=None,
           reflected=False, all_heads=False, edges=None):
    from portrait_screen_sets import _picture
    crop, _ = m.align_screen(image, align, allow_closeup=True)
    if not m.face_confirmed(crop, align):
        return dict(raw=_picture(crop), rows=[], tested=0, unconfirmed=True, shared=True)
    faces = list(predictions(crop, predict))
    return compose(crop, faces, predict=predict, inverse_grid=inverse_grid,
                   landmarks=landmarks, exposure=exposure, heads=heads, reflected=reflected, all_heads=all_heads, edges=edges)


def main():
    from portrait_screen_sets import report
    from restore_portrait_set import align, restoration_runner
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", action="store_true", help="Use the CPU comparison path")
    parser.add_argument("--inverse-grid", action="store_true",
                        help="Try a bilinear grid inverse on aligned screen crops")
    parser.add_argument("--exposure", action="store_true",
                        help="Compensate exposure on weak resampled observations")
    parser.add_argument("--landmarks", type=Path, metavar="HR_NOSA_ONNX",
                        help="Retain distinct, repeatable eye or mouth openings")
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--joint-heads", type=Path, metavar="HEADS_ONNX",
                        help="Try additional views from a reduced observation")
    parser.add_argument("--reflected", action="store_true",
                        help="Check the joint estimate against a mirror crop of the same face")
    parser.add_argument("--all-heads", action="store_true",
                        help="Also evaluate the previews excluded by early deduplication")
    parser.add_argument("--edge-model", type=Path, help="Test a learned contour ensemble on the joint estimate")
    args = parser.parse_args()
    if args.edge_model and not args.joint_heads:
        parser.error('--edge-model requires --joint-heads')
    if args.all_heads and not args.joint_heads:
        parser.error('--all-heads requires --joint-heads')
    if args.reflected and not args.joint_heads:
        parser.error('--reflected requires --joint-heads')
    cv2.setNumThreads(1)
    cv2.ipp.setUseIPP(False)
    predict = restoration_runner(args.models / "gfpgan-v1.4-fp32.onnx", not args.cpu)
    landmarks = None
    if args.landmarks:
        from portrait_opening import runner
        landmarks = runner(args.landmarks, not args.cpu)
    edges = None
    heads = None
    if args.joint_heads:
        from portrait_joint_heads import runner
        heads = runner(args.joint_heads)
        if args.edge_model:
            edges = runner(args.edge_model)
    studies = []
    for path in args.sources:
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 1)
        if image is None:
            raise ValueError(f"Cannot decode {path}")
        studies.append(study(image, lambda x: align(x, args.models), predict,
                             inverse_grid=args.inverse_grid, landmarks=landmarks,
                             exposure=args.exposure, heads=heads, reflected=args.reflected,
                             all_heads=args.all_heads, edges=edges))
    report(studies, args.output)


if __name__ == "__main__":
    main()