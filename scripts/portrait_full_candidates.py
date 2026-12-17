"""Offline full-crop portrait hypotheses. No reference, retrieval or network input."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import portrait_full_anchor as anchor
from portrait_full_alignment import aligned
import portrait_full_views as views
import portrait_full_shadows as shadows
import portrait_generator_shapes as generator
import portrait_opening as opening
import portrait_shared_appearance as shared
import portrait_style_feedback as style


def motion(raw, path, device, encode, decode, infer, existing, *, explore):
    from portrait_exposure_states import runner, states
    from portrait_exposure_select import choose, options

    model, hardware = runner(path, device)
    residual = states(raw, model)
    views = options(raw, residual, encode, decode)
    if existing:
        # Avoid adding a noticeably softer duplicate of a sharp appearance.
        floor = float(np.median([row[2]['detail'] for row in existing]))*.90
        choices = choose(raw, views, infer, existing)
        choices = list(existing)+[row for row in choices[len(existing):] if row[2]['detail'] >= floor]
    else:
        choices = choose(raw, views, infer)
    if not explore:
        # In a standalone exposure study favor measured outlines over the
        # decoder's sharper but sometimes displaced features.
        from portrait_exposure_fusion import revise
        choices = revise(raw, views[6], views[5], views[12], choices)
    if explore and len(choices) < 4:
        from portrait_exposure_endpoints import input_view, supplement
        guide = input_view(raw)
        conditioned = residual if guide is raw else states(guide, model)
        choices = supplement(raw, conditioned, encode, decode, infer, choices)
    return choices, hardware


def predict(raw, gfpgan, landmarks, *, cpu=False, motion_model=None, motion_only=False, grid_views=False,
            sharp_portraits=False, expression_views=False):
    if expression_views and not sharp_portraits:
        raise ValueError('Expression views require sharp portraits')
    if sharp_portraits and (grid_views or motion_model is not None or motion_only):
        raise ValueError('Sharp appearance is a separate full-crop mode')
    if motion_only and motion_model is None:
        raise ValueError('A temporal model is required for motion-only mode')
    for device in (['CPU'] if cpu else ['GPU', 'CPU']):
        try:
            encode, decode, devices = style.split_runner(gfpgan, device, transform=generator.steer)
            infer = opening.runner(landmarks, device == 'GPU')
            if sharp_portraits:
                import portrait_sharp_appearance as sharp
                pics = sharp.proposals(raw, encode, decode)
                selected = sharp.select(raw, pics, infer)
                if expression_views:
                    from portrait_expression_views import supplement
                    selected = supplement(raw, selected, encode, decode, infer)
                return selected, devices
            rows = []
            if not motion_only:
                priors = list(views.proposals(raw, encode, decode))
                pics = anchor.pool(raw, priors)
                if shadows.dark(raw):
                    for j, prior in enumerate(shadows.generate(raw, encode, decode), 25):
                        pics[j] = anchor.anchor(raw, prior)
                records = anchor.measurements(raw, pics)
                rows = anchor.select(pics, records, infer)
            if motion_model is not None and len(rows) < 4:
                rows, hardware = motion(raw, motion_model, device, encode, decode, infer, rows,
                                        explore=not motion_only)
                devices = [*devices, hardware]
            if grid_views and not motion_only and motion_model is None:
                from portrait_grid_views import supplement
                rows = supplement(raw, encode, decode, rows)
            return rows, devices
        except RuntimeError:
            if device == 'CPU':
                raise


def export(path, raw, selected, devices):
    path.mkdir()
    records = []

    def write(name, image):
        ok, encoded = cv2.imencode('.png', image)
        if not ok:
            raise OSError('Cannot encode image')
        with (path/name).open('xb') as f:
            f.write(encoded.tobytes())

    write('input.png', raw)
    for j, image, m in selected:
        write(f'candidate-{j}.png', image)
        write(f'replay-{j}.png', shared.replay(raw, image)[0])
        records.append(dict(index=j, structural_agreement=m['mean'], weakest_region=m['min'],
                            replay_correlation=m['correlation'], detail=m['detail'],
                            high_frequency_residual=m['noise']))
        if 'distinction' in m:
            records[-1]['distinction'] = m['distinction']
        if m.get('condition') == 'expression-view':
            records[-1].update(changes=m['changes'], opening_heights=m['openings'])
        if 'spread_factor' in m:
            records[-1]['spread_factor'] = m['spread_factor']
        if 'condition' in m:
            records[-1]['condition'] = m['condition']
        if 'axis_degrees' in m:
            records[-1].update(axis_degrees=m['axis_degrees'], reversal_score=m['reversal_score'],
                               texture_level=m['texture_level'])
        if 'detail_source' in m:
            records[-1].update(detail_source=m['detail_source'], motion_change=m['motion_change'])
        if 'optical_replay' in m:
            name = f'optical-{j}.png'
            write(name, m['optical_replay'])
            angle, major, minor = m['optical_params']
            records[-1]['optics'] = dict(replay=name, angle_degrees=angle, major_sigma=major,
                                         minor_sigma=minor, agreement=m['optical_regions'])
        if 'local_guide' in m:
            guide = f'guide-{j}.png'
            write(guide, m['local_guide'])
            records[-1]['guide'] = guide
        if 'projection' in m:
            guide = f'guide-{j}.png'
            write(guide, m['guide'])
            records[-1].update(guide=guide, projection=m['projection'], guide_match=m['guide_match'])
            if 'projected_regions' in m:
                records[-1]['projected_regions'] = m['projected_regions']
            if 'exposure' in m:
                # The shutter simulation and fitted shifts belong to the source trajectory.
                records[-1]['motion_basis'] = guide
        if 'exposure' in m:
            write(f'exposure-{j}.png', m['exposure'])
            records[-1].update(endpoint=m['endpoint'], moving_agreement=m['moving_mean'],
                               moving_regions=m['moving_regions'], joint_regions=m['joint_regions'],
                               region_shifts=m['shifts'])
    with (path/'results.json').open('x', encoding='utf8') as f:
        json.dump(dict(generator_devices=devices, hypotheses=records,
                       warning='Generated appearances may be wrong or incomplete. Scores are not probabilities.'),
                  f, indent=2, allow_nan=False)


def main():
    import restore_portrait_set as restore

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path, help='New directory')
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--landmarks', type=Path, required=True)
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--motion-model', type=Path,
                        help='Supplement full-crop views with an offline short-exposure ONNX model')
    parser.add_argument('--motion-only', action='store_true',
                        help='Study just the temporal branch, which can abstain')
    parser.add_argument('--grid-views', action='store_true', help='Try a separate screen highlight interpretation')
    parser.add_argument('--sharp-portraits', action='store_true',
                        help='Generate separately checked sharp full-face appearances')
    parser.add_argument('--expression-views', action='store_true',
                        help='Try more sharp views, checking for stable changes in eye or mouth opening')
    args = parser.parse_args()
    if args.expression_views and not args.sharp_portraits:
        parser.error('--expression-views requires --sharp-portraits')
    if args.sharp_portraits and (args.grid_views or args.motion_model or args.motion_only):
        parser.error('--sharp-portraits cannot be combined with motion or grid views')
    if args.grid_views and args.motion_model:
        parser.error('--grid-views applies only to standalone full-crop predictions')
    if args.motion_only and args.motion_model is None:
        parser.error('--motion-only requires --motion-model')
    if args.output.exists():
        parser.error('Output already exists')
    cv2.setNumThreads(1)
    cv2.ipp.setUseIPP(False)
    photo = cv2.imdecode(np.frombuffer(args.input.read_bytes(), np.uint8), 1)
    if photo is None:
        parser.error('Invalid image')

    def align(image):
        return restore.align(image, args.models)

    try:
        raw = aligned(photo, align)
    except ValueError as exc:
        parser.error(str(exc))
    selected, devices = predict(raw, args.models/'gfpgan-v1.4-fp32.onnx', args.landmarks, cpu=args.cpu,
                                motion_model=args.motion_model, motion_only=args.motion_only,
                                grid_views=args.grid_views, sharp_portraits=args.sharp_portraits,
                                expression_views=args.expression_views)
    export(args.output, raw, selected, devices)


if __name__ == '__main__':
    main()
