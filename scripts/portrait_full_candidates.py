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


def predict(raw, gfpgan, landmarks, *, cpu=False):
    for device in (['CPU'] if cpu else ['GPU', 'CPU']):
        try:
            encode, decode, devices = style.split_runner(gfpgan, device, transform=generator.steer)
            priors = list(views.proposals(raw, encode, decode))
            pics = anchor.pool(raw, priors)
            if shadows.dark(raw):
                for j, prior in enumerate(shadows.generate(raw, encode, decode), 25):
                    pics[j] = anchor.anchor(raw, prior)
            records = anchor.measurements(raw, pics)
            infer = opening.runner(landmarks, device == 'GPU')
            return anchor.select(pics, records, infer), devices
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
    args = parser.parse_args()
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
    selected, devices = predict(raw, args.models/'gfpgan-v1.4-fp32.onnx', args.landmarks, cpu=args.cpu)
    export(args.output, raw, selected, devices)


if __name__ == '__main__':
    main()
