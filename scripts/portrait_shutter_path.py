"""Evaluate a complete shutter path before selecting distinct single-image hypotheses."""
from itertools import combinations

import cv2
import numpy as np

import portrait_appearance_screen as screen
import portrait_full_anchor as anchor
import portrait_shared_appearance as shared
from portrait_exposure_states import render, states
from portrait_full_difference import compare
from portrait_screen_alternatives import REGIONS
from portrait_screen_hypotheses import _bytes, _check, blur


def proposals(raw, model):
    return list(render(raw, states(raw, model), 1.5, 1.8))


def support(raw, pictures):
    """Test joint exposure and bounded regional shifts without altering outputs."""
    _check(raw)
    if len(pictures) != 4:
        raise ValueError('Expected a four-view shutter sequence')
    for p in pictures:
        _check(p)
    # Trapezoidal rule on the four equally spaced samples.
    average = _bytes(np.average(pictures, axis=0, weights=[1, 2, 2, 1]))
    source = shared.band(raw, (4., 16.))
    joint = shared.agreement(source, shared.band(average, (4., 16.)))
    shifts = []
    for p in pictures:
        field = shared.band(p, (4., 16.))
        regions = {}
        for name, (x, y, w, h) in REGIONS.items():
            crop = source[y-h:y+h, x-w:x+w]
            context = field[y-h-8:y+h+8, x-w-8:x+w+8]
            if min(crop.std(), context.std()) < .5:
                regions[name] = (0., 0, 0)
                continue
            corr = cv2.matchTemplate(context, crop, cv2.TM_CCOEFF_NORMED)
            _, strength, _, (u, v) = cv2.minMaxLoc(corr)
            regions[name] = (strength, u-8, v-8)
        shifts.append(regions)
    return joint, shifts


def follows(joint, shifts, i):
    """Require support from both ends and an ordered motion across the exposure."""
    if min(joint.values()) < .80 or np.mean(list(joint.values())) < .93:
        return False
    scores = [q[0] for q in shifts[i].values()]
    if min(scores) < .75 or np.mean(scores) < .90:
        return False
    stable = 0
    for name in joint:
        path = np.array([view[name][1:] for view in shifts], dtype=np.float32)
        drift = path[-1]-path[0]
        expected = path[0]+np.arange(4)[:, None]*drift/3.
        if (np.linalg.norm(path.mean(0)) <= 2. and
                np.max(np.linalg.norm(path-expected, axis=1)) <= 3.):
            stable += 1
    return stable >= 3


def grid_energy(raw):
    """Detect narrow periodic interference independently of facial sharpness."""
    y = shared.luminance(raw)[128:448, 96:416]
    tile = y-blur(y, 1.2)
    taper = np.hanning(len(tile))
    spectrum = np.abs(np.fft.rfft2(tile*taper[:, None]*taper[None, :]))**2
    x = np.fft.rfftfreq(len(tile))
    y = np.fft.fftfreq(len(tile))
    values = spectrum[np.hypot(x[None, :], y[:, None]) > .18]
    return float(values.max()/max(values.sum(), 1.))


def select(raw, pictures):
    joint, shifts = support(raw, pictures)
    if grid_energy(raw) > .02:
        return []
    region = np.s_[180:399, 134:376]
    y = shared.luminance(raw)
    if (y-blur(y, .7))[region].std() > 4.:
        return []
    orig = shared.band(raw, (.65, 2.2))[region].std()
    records = anchor.measurements(raw, dict(enumerate(pictures)))
    accepted = {}
    for i, m in records.items():
        if (m['noise'] > .60*m['pre_detail'] or
                not max(.85, orig*1.06) <= m['pre_detail'] <= max(7.5, orig*1.8)):
            continue
        direct = (m['mean'] >= .90 and m['min'] >= .75 and
                  m['correlation'] >= .90 and m['mid'] >= .60)
        if direct or (m['correlation'] >= .75 and m['mid'] >= .50 and follows(joint, shifts, i)):
            accepted[i] = (i, pictures[i], m)
    if len(accepted) <= 1:
        return list(accepted.values())
    gap, _ = compare({i: row[1] for i, row in accepted.items()})
    # Prefer central states and never add a frame just to fill the set.
    order = [i for i in (2, 1, 3, 0) if i in accepted]
    for size in range(len(order), 0, -1):
        for subset in combinations(order, size):
            if subset[0] != order[0]:
                continue
            rows = [accepted[i] for i in subset]
            if (all(p in gap for p in combinations(sorted(subset), 2))
                    and len(screen._visible_subset(rows)) == size):
                return rows
    return []


def predict(raw, path, *, cpu=False, detail_model=None, explore_shutter=False, motion_consensus=False):
    from portrait_exposure_states import runner

    _check(raw)

    def explore(pictures, rows, alternative):
        if explore_shutter and rows and len(rows) < 4:
            from portrait_shutter_extent import supplement
            rows = supplement(raw, pictures, rows)
        if alternative is not None:
            from portrait_motion_consensus import supplement as expand
            rows = expand(raw, alternative, rows)
        return rows

    for device in (('CPU',) if cpu else ('GPU', 'CPU')):
        try:
            model, hardware = runner(path, device)
            if motion_consensus:
                from portrait_motion_consensus import branches
                pictures, alternative = branches(raw, model)
            else:
                pictures, alternative = proposals(raw, model), None
        except RuntimeError:
            if device == 'GPU':
                continue
            raise
        rows = select(raw, pictures)
        if detail_model is None or not rows or len(rows) >= 4:
            return explore(pictures, rows, alternative), hardware
        import portrait_shutter_detail as detail
        devices = []

        def refine(image):
            if not devices:
                process, loaded = detail.decoder(raw, detail_model, device)
                devices.append((process, loaded))
            return devices[0][0](image)

        try:
            output = detail.supplement(raw, pictures, rows, refine)
        except RuntimeError:
            if device == 'GPU':
                continue
            raise
        return explore(pictures, output, alternative), [hardware, devices[0][1]] if devices else hardware


def resolve(raw, path, fallback=None, *, cpu=False, detail_model=None, recovery_model=None,
            explore_shutter=False, motion_consensus=False, project_detail=False, direction_model=None, local_model=None,
            optical_preview=False, layer_model=None, shutter_interval=False):
    """Only invoke the full-crop decoder if the motion branch abstains."""
    if shutter_interval and optical_preview:
        raise ValueError('Shutter interval excludes optical preview')
    if layer_model is not None and (detail_model is None or optical_preview):
        raise ValueError('Motion layers require detail and exclude optical preview')
    if optical_preview and (local_model is None or detail_model is None):
        raise ValueError('Optical preview requires local and GFPGAN models')
    if direction_model is not None and detail_model is None:
        raise ValueError('Directional pairs require a GFPGAN model')
    if project_detail and detail_model is None:
        raise ValueError('Projected detail requires a GFPGAN model')
    rows, devices = predict(raw, path, cpu=cpu, detail_model=detail_model, explore_shutter=explore_shutter,
                            motion_consensus=motion_consensus)
    if rows and recovery_model is not None:
        from portrait_shutter_recovery import recover
        rows, devices = recover(raw, rows, recovery_model, devices, cpu=cpu)
    if rows and project_detail:
        from portrait_projected_detail import enhance
        rows, devices = enhance(raw, rows, detail_model, devices, cpu=cpu)
    if rows and direction_model is not None:
        from portrait_directional_pair import expand
        rows, devices = expand(raw, rows, direction_model, detail_model, devices, cpu=cpu)
    if rows and local_model is not None:
        from portrait_local_shutter import expand as local_expand
        rows, devices = local_expand(raw, rows, local_model, devices, cpu=cpu)
    if rows and layer_model is not None:
        from portrait_motion_layers import expand as layer_expand
        rows, devices = layer_expand(raw, rows, path, layer_model, detail_model, devices, cpu=cpu)
    if rows and shutter_interval:
        from portrait_shutter_interval import expand as interval_expand
        rows, devices = interval_expand(raw, rows, path, devices, cpu=cpu)
    if rows and optical_preview:
        from portrait_optical_preview import expand as optical_expand
        rows, devices = optical_expand(raw, rows, detail_model, devices, cpu=cpu)
    if rows or fallback is None:
        return rows, devices
    full, hardware = fallback(raw)
    return full, [devices, hardware]


def main():
    import argparse
    from pathlib import Path
    from portrait_full_alignment import aligned
    from portrait_full_candidates import export

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path, help='New output directory')
    parser.add_argument('--motion-model', type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--aligned', action='store_true', help='Input is already a 512px aligned crop')
    group.add_argument('--models', type=Path, help='Local face alignment model directory')
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--fallback-landmarks', type=Path,
                        help='Use full-crop models if temporal evidence is insufficient')
    parser.add_argument('--detail-model', type=Path,
                        help='Optional GFPGAN ONNX for independently verified moving endpoints')
    parser.add_argument('--recovery-model', type=Path,
                        help='Optional PCFlow model to refine uncertain middle states')
    parser.add_argument('--grid-views', action='store_true', help='Try a separate screen highlight interpretation')
    parser.add_argument('--explore-shutter', action='store_true',
                        help='Try nearby shutter extents for additional verified motion endpoints')
    parser.add_argument('--motion-consensus', action='store_true',
                        help='Check additional distinct motion endpoints across transformed views')
    parser.add_argument('--project-detail', action='store_true',
                        help='Project fine GFPGAN gradients onto soft motion estimates and save their guides')
    parser.add_argument('--direction-model', type=Path,
                        help='Optional direction-trained shutter model to split a single supported middle view')
    parser.add_argument('--local-model', type=Path,
                        help='Optional full-resolution residual model for unmodified middle estimates')
    parser.add_argument('--shutter-interval', action='store_true',
                        help='Try two supported looks within the estimated shutter interval')
    parser.add_argument('--layer-model', type=Path, help='Experimental 384px joint shutter refinement model')
    parser.add_argument('--optical-preview', action='store_true',
                        help='Experimental face-only optical rendering of a local shutter estimate')
    parser.add_argument('--expression-fallback', action='store_true',
                        help='Use sharp expression views for the full-face fallback')
    args = parser.parse_args()
    if args.expression_fallback and (not args.fallback_landmarks or args.grid_views):
        parser.error('--expression-fallback requires --fallback-landmarks and excludes --grid-views')
    if args.shutter_interval and args.optical_preview:
        parser.error('--shutter-interval excludes --optical-preview')
    if args.layer_model and (not args.detail_model or args.optical_preview):
        parser.error('--layer-model requires --detail-model and excludes --optical-preview')
    if args.optical_preview and not (args.local_model and args.detail_model):
        parser.error('--optical-preview requires --local-model and --detail-model')
    if args.direction_model and not args.detail_model:
        parser.error('--direction-model requires --detail-model')
    if args.project_detail and not args.detail_model:
        parser.error('--project-detail requires --detail-model')
    if args.grid_views and not args.fallback_landmarks:
        parser.error('--grid-views requires --fallback-landmarks')
    if args.fallback_landmarks and args.models is None:
        parser.error('--fallback-landmarks requires --models')
    if args.output.exists():
        parser.error('Output already exists')
    cv2.setNumThreads(1)
    cv2.ipp.setUseIPP(False)
    photo = cv2.imdecode(np.frombuffer(args.input.read_bytes(), np.uint8), 1)
    if photo is None:
        parser.error('Invalid image')
    try:
        if args.aligned:
            _check(photo)
            raw = photo
        else:
            import restore_portrait_set as restore
            raw = aligned(photo, lambda x: restore.align(x, args.models))
        def fallback(image):
            import portrait_full_candidates as full
            if args.expression_fallback:
                return full.predict(image, args.models/'gfpgan-v1.4-fp32.onnx', args.fallback_landmarks,
                                    cpu=args.cpu, sharp_portraits=True, expression_views=True)
            return full.predict(image, args.models/'gfpgan-v1.4-fp32.onnx',
                                args.fallback_landmarks, cpu=args.cpu, grid_views=args.grid_views)

        selected, hardware = resolve(raw, args.motion_model,
                                     fallback if args.fallback_landmarks else None, cpu=args.cpu,
                                     detail_model=args.detail_model, recovery_model=args.recovery_model,
                                     explore_shutter=args.explore_shutter, motion_consensus=args.motion_consensus,
                                     project_detail=args.project_detail, direction_model=args.direction_model,
                                     local_model=args.local_model, optical_preview=args.optical_preview,
                                     layer_model=args.layer_model, shutter_interval=args.shutter_interval)
    except ValueError as exc:
        parser.error(str(exc))
    export(args.output, raw, selected, hardware)


if __name__ == '__main__':
    main()
