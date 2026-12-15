"""Build an offline residual model from an explicit training split of a local ZIP."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np

import portrait_joint_heads as joint
import portrait_residual_modes as modes


def example(clear, side, predict):
    if side not in (16, 32) or clear is None or clear.shape != (512, 512, 3) or clear.dtype != np.uint8:
        raise ValueError("Expected an aligned 512px BGR8 portrait and a 16px or 32px camera")
    block = 512//side
    sums = clear.astype(np.int32).reshape(side, block, side, block, 3).sum((1, 3))
    raw = np.uint8((sums+block**2//2)//block**2)
    draft = next(joint.candidates(raw, predict))
    target = cv2.resize(clear, (128, 128), interpolation=cv2.INTER_AREA)
    return np.stack([cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) for x in (draft, target)])


def train(archive, split, side, predict):
    names = split['train']
    if not names or len(set(names)) != len(names) or set(names).intersection(split['test']):
        raise ValueError("Expected unique training files disjoint from test files")
    pairs = np.empty((len(names), 2, 128, 128), np.uint8)
    with zipfile.ZipFile(archive) as source:
        for i, name in enumerate(names):
            pic = cv2.imdecode(np.frombuffer(source.read(name), np.uint8), 1)
            pairs[i] = example(pic, side, predict)
    return modes.fit(pairs)


def export(path, stats, side, head_path):
    digest = hashlib.sha256(head_path.read_bytes()).digest()
    with path.open("xb") as stream:
        np.savez(stream, side=np.int32(side), head=np.frombuffer(digest, np.uint8), **stats)


def load_checked(path, side, head_path):
    with np.load(path, allow_pickle=False) as bundle:
        if bundle['side'].item() != side or bundle['head'].tobytes() != hashlib.sha256(head_path.read_bytes()).digest():
            raise ValueError("Residual statistics do not match the camera or preview model")
    return modes.load(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--split', type=Path, required=True)
    parser.add_argument('--joint-heads', type=Path, required=True)
    parser.add_argument('--side', type=int, choices=(16, 32), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ipp.setUseIPP(False)
    split = json.loads(args.split.read_text(encoding='utf-8-sig'))
    stats = train(args.archive, split, args.side, joint.runner(args.joint_heads))
    export(args.output, stats, args.side, args.joint_heads)


if __name__ == '__main__':
    main()
