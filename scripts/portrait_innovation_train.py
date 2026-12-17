"""Fit the innovation model offline from a local split of aligned 512px training images."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

import portrait_innovation as innovation
import portrait_joint_heads as joint


def paired(image, predict):
    if image is None or image.dtype != np.uint8 or image.shape != (512, 512, 3):
        raise ValueError('Expected a 512px aligned BGR8 portrait')
    raw = joint.BlockMeanCamera(16).forward(image)
    candidate = next(joint.candidates(raw, predict))
    coarse = cv2.cvtColor(candidate, cv2.COLOR_BGR2GRAY)
    truth = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (128, 128), interpolation=cv2.INTER_AREA)
    return coarse, truth


def train(archive, split, predict, output, *, edge=False):
    minimum = 128 if edge else 64
    names = split['train']
    if (not isinstance(names, list) or len(names) < minimum or not all(isinstance(n, str) for n in names)
            or len(set(names)) != len(names) or set(names).intersection(split.get('test', []))):
        raise ValueError(f'Require {minimum} or more distinct training filenames separate from test files')
    coarse = np.empty((len(names), 128, 128), np.uint8)
    truth = np.empty_like(coarse)
    with ZipFile(archive) as data:
        for i, name in enumerate(names):
            image = cv2.imdecode(np.frombuffer(data.read(name), np.uint8), cv2.IMREAD_COLOR)
            coarse[i], truth[i] = paired(image, predict)
    if edge:
        from portrait_edge_train import train as fit_edges
        return fit_edges(coarse, truth, output)
    weights, mean, modes = innovation.fit(coarse, truth)
    with output.open('xb') as handle:
        np.savez(handle, version=1, weights=weights, mean=mean, modes=modes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'split', 'joint-heads', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--edge', action='store_true',
                        help='Train the conditional ONNX model directly without a pair cache')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ipp.setUseIPP(False)
    split = json.loads(args.split.read_text('utf-8-sig'))
    train(args.archive, split, joint.runner(args.joint_heads), args.output, edge=args.edge)


if __name__ == '__main__':
    main()
