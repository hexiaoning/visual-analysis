"""Offline research runner for a single aligned 16/32-pixel block-mean observation."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import portrait_feature_patterns as patterns
import portrait_generator_shapes as generator
import portrait_joint_heads as joint
import portrait_paired_motion as paired
import portrait_registered_detail as detail
import portrait_repeatable_motion as motion
import portrait_set_selection as selection
import portrait_style_feedback as style


def propose(raw, center, cost, bank, *, replace_center=False):
    """Keep the baseline by default. No clear reference participates in selection."""
    if not np.isfinite(cost) or cost < 0.:
        raise ValueError("Invalid baseline replay loss")
    images, errors = [center], [cost]
    for image, error in paired.render(raw, center, bank):
        images.append(image)
        errors.append(error)
    eligible = [j for j in range(1, len(images)) if errors[j]**2 <= 2*cost**2]
    distinct = patterns.supplement(images, motion.signatures(images))
    chosen = [0, *motion.extend((0,), eligible, distinct, errors)]
    if replace_center:
        chosen = selection.select(images, errors, distinct, len(chosen))
    return [(j, images[j], errors[j]) for j in chosen]


def predict(raw, head, bank, model, *, cpu=False, replace_center=False):
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    for device in (['CPU'] if cpu else ['GPU', 'CPU']):
        try:
            encode, decode, devices = style.split_runner(model, device, transform=generator.steer)
            _, primary = generator._prepare(raw, head, encode, decode)
            break
        except RuntimeError:
            if device == 'CPU':
                raise
    cost = float(np.mean((np.float32(camera.forward(primary))-raw)**2)**.5)
    center = camera.project_smooth(raw, primary)
    return propose(raw, center, cost, bank, replace_center=replace_center), devices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path, help='New directory for results')
    parser.add_argument('--joint-heads', type=Path, required=True)
    parser.add_argument('--gfpgan', type=Path, required=True)
    parser.add_argument('--bank', type=Path, required=True, help='From portrait_registered_train.py')
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--replace-center', action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ipp.setUseIPP(False)
    raw = cv2.imdecode(np.frombuffer(args.input.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    camera = joint.BlockMeanCamera(512//joint._side(raw))
    bank = detail.Bank(np.load(args.bank, allow_pickle=False, mmap_mode='r'))
    results, devices = predict(raw, joint.runner(args.joint_heads), bank, args.gfpgan,
                               cpu=args.cpu, replace_center=args.replace_center)
    args.output.mkdir()
    records = []
    for j, pic, error in results:
        if not camera.contains(raw, pic):
            raise ArithmeticError("Invalid replay")
        name = f'candidate-{j}.png'
        success, data = cv2.imencode('.png', pic)
        if not success:
            raise OSError("Failed to encode candidate")
        with (args.output/name).open('xb') as f:
            f.write(data.tobytes())
        records.append(dict(file=name, pre_projection_rmse=error))
    with (args.output/'results.json').open('x', encoding='utf8') as f:
        json.dump(dict(gfpgan_devices=devices, hypotheses=records), f, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
