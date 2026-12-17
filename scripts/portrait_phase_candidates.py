"""Offline research CLI for single-observation portrait phase consensus."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import portrait_generator_shapes as generator
import portrait_innovation as innovation
import portrait_joint_heads as joint
import portrait_opening as opening
import portrait_phase_consensus as phase
import portrait_phase_cover as cover
import portrait_shared_appearance as shared
import portrait_style_feedback as style


def pool(raw, head, model, encode, decode):
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    _, draft = generator._prepare(raw, head, encode, decode)
    cost = float(np.mean((np.float32(camera.forward(draft))-raw)**2)**.5)
    views = [(camera.project_smooth(raw, draft), cost)]
    views.extend(innovation.render(raw, head, model, encode, decode))
    views.extend(phase.phases(raw, head, model, encode, decode))
    if len(views) != 14:
        raise ValueError("Expected a baseline, nine conditional faces and four phase views")
    pic, j, error = phase.consensus(raw, [views[i][0] for i in cover.VIEWS])
    # Projection may make fusion artificially attractive. Also charge the
    # error measured on its unprojected primary donor.
    views.append((pic, max(error, views[cover.VIEWS[j]][1])))
    return tuple(zip(*views))


def predict(raw, head, model, gfpgan, *, screen=None, infer=None, cpu=False, check_eyes=False, full_detail=False):
    check_eyes = check_eyes or full_detail
    if check_eyes and screen is None:
        raise ValueError("Eye review needs the original aligned photograph")
    for device in (['CPU'] if cpu else ['GPU', 'CPU']):
        try:
            encode, decode, devices = style.split_runner(gfpgan, device, transform=generator.steer)
            pics, errors = pool(raw, head, model, encode, decode)
            rows = cover.assess(raw, pics, errors, screen=screen, infer=infer)
            if check_eyes:
                from portrait_phase_eyes import adjust
                rows = adjust(screen, pics, rows, infer)
            if full_detail:
                from portrait_phase_detail import recover, include
                corrected, _ = recover(screen, encode, decode)
                rows = include(screen, rows, corrected, infer)
            return rows, devices
        except RuntimeError:
            if device == 'CPU':
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path, help='New directory')
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--joint-heads', type=Path, required=True)
    parser.add_argument('--edge', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--landmarks', type=Path, help='Full photo, use the specified landmark model')
    mode.add_argument('--blocks', action='store_true', help='Aligned 16px or 32px block observation')
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--check-eyes', action='store_true',
                        help='Review both eyes against phase predictions on a full photograph')
    parser.add_argument('--full-detail', action='store_true',
                        help='Enable eye review plus direct inference on the full aligned crop')
    args = parser.parse_args()
    args.check_eyes = args.check_eyes or args.full_detail
    if args.check_eyes and args.blocks:
        parser.error('--check-eyes and --full-detail need --landmarks')
    if args.output.exists():
        parser.error('Output already exists')
    cv2.setNumThreads(1)
    cv2.ipp.setUseIPP(False)
    photo = cv2.imdecode(np.frombuffer(args.input.read_bytes(), np.uint8), 1)
    if photo is None:
        raise ValueError('Invalid input')
    screen = infer = None
    if args.blocks:
        joint._side(photo)
        raw = photo
    else:
        import restore_portrait_set as restore

        def align(image):
            return restore.align(image, args.models)

        screen, _ = shared.align_screen(photo, align, allow_closeup=True)
        if not shared.face_confirmed(screen, align):
            raise ValueError('Unconfirmed face')
        raw = style.screen_input(screen)
        infer = opening.runner(args.landmarks, not args.cpu)
    rows, devices = predict(raw, joint.runner(args.joint_heads), innovation.load(args.edge),
                            args.models/'gfpgan-v1.4-fp32.onnx', screen=screen, infer=infer, cpu=args.cpu,
                            check_eyes=args.check_eyes, full_detail=args.full_detail)
    args.output.mkdir()

    def write(name, image):
        ok, encoded = cv2.imencode('.png', image)
        if not ok:
            raise OSError('Cannot encode image')
        with (args.output/name).open('xb') as f:
            f.write(encoded.tobytes())

    write('input.png', raw if args.blocks else screen)
    records = []
    for j, img, score in rows:
        write(f'candidate-{j}.png', img)
        if args.blocks:
            replay = joint.BlockMeanCamera(512//len(raw)).forward(img)
            band = shared.band(img, (.65, 2.2))[180:399, 134:376]
            info = dict(replay_error_before_projection=score, detail=float(band.std()))
        else:
            replay = shared.replay(screen, img)[0]
            info = dict(eye_adjusted=score.get('eye_adjusted', False), structural_agreement=score['mean'], replay_correlation=score['correlation'],
                        detail=score['detail'])
        write(f'replay-{j}.png', replay)
        records.append(dict(index=j, **info))
    with (args.output/'results.json').open('x', encoding='utf8') as f:
        json.dump(dict(generator_devices=devices, blocks=args.blocks, check_eyes=args.check_eyes,
                       full_detail=args.full_detail, hypotheses=records,
                       warning='Generated hypotheses. Scores do not indicate identity or probability.'),
                  f, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
