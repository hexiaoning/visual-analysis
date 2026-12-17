"""Calibrate preview measurements from a local archive of paired observations."""
import argparse
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np

import portrait_conditional_rerank as rank
import portrait_joint_heads as joint
import portrait_opening as opening


def build(archive, split, head, infer, side, count, reserve):
    names = split['train']
    if (not isinstance(names, list) or not all(isinstance(k, str) for k in names)
            or len(names) != len(set(names)) or set(names).intersection(split.get('test', []))
            or side not in (16, 32) or count < 32 or not 16 <= reserve <= 4096
            or count+reserve > len(names)):
        raise ValueError("Need distinct training files and a separate calibration subset")
    camera = joint.BlockMeanCamera(512//side)
    previews, targets = [], []
    with zipfile.ZipFile(archive) as z:
        for name in np.random.default_rng(349651).permutation(names).tolist():
            pic = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR)
            if pic is None or pic.shape != (512, 512, 3):
                raise ValueError("Expected aligned 512px training portraits")
            try:
                target = rank.measure(pic, infer)
                x = rank.guide(camera.forward(pic), head, infer)
            except ValueError:
                continue
            previews.append(x)
            targets.append(target)
            if len(targets) == count+reserve:
                return rank.fit(previews, targets, count)
    raise ValueError("Not enough reliable landmark measurements")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('split', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--joint-heads', type=Path, required=True)
    parser.add_argument('--landmarks', type=Path, required=True)
    parser.add_argument('--side', choices=(16, 32), type=int, required=True)
    parser.add_argument('--count', type=int, default=256)
    parser.add_argument('--reserve', type=int, default=64)
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    cv2.setNumThreads(1)
    cv2.ipp.setUseIPP(False)
    split = json.loads(args.split.read_text(encoding='utf-8-sig'))
    params = build(args.archive, split, joint.runner(args.joint_heads),
                   opening.runner(args.landmarks, not args.cpu), args.side, args.count, args.reserve)
    with args.output.open('xb') as f:
        np.savez(f, **params, side=args.side, head=rank.fingerprint(args.joint_heads),
                 landmarks=rank.fingerprint(args.landmarks))


if __name__ == '__main__':
    main()
