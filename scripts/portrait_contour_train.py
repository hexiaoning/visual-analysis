"""Build contour regression models from a local, training-only split."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np

import portrait_contour_model as model
import portrait_opening as opening
import portrait_shape_statistics as stats


def samples(archive, names, infer):
    if len(names) != len(set(names)):
        raise ValueError("Duplicate training sample")
    with zipfile.ZipFile(archive) as z:
        for name in names:
            pic = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), 1)
            if pic is None or pic.shape != (512, 512, 3):
                raise ValueError("Expected aligned 512px training faces")
            low = []
            # Quantize once at each resolution. Downsampling an already
            # quantized 32px crop can alter a 16px observation.
            for side in (16, 32):
                k = 512//side
                total = pic.reshape(side, k, side, k, 3).sum((1, 3), dtype=np.int32)
                low.append(((total+k*k//2)//(k*k)).astype(np.uint8))
            yield stats.locate(pic, infer), *low


def train(rows, output, landmarks):
    paths = [output/f'contour-{side}.npz' for side in (16, 32)]
    if any(p.exists() for p in paths):
        raise FileExistsError("Existing contour model")
    valid = []
    for p, small, large in rows:
        try:
            stats.frame(p)
        except ValueError:
            continue
        valid.append((p, small, large))
    count = int(.8*len(valid))
    if count < 16 or len(valid)-count < 8:
        raise ValueError("Insufficient usable training and calibration faces")
    output.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(landmarks.read_bytes()).hexdigest()
    pts, *inputs = zip(*valid)
    for x, path in zip(inputs, paths):
        fitted = model.fit(x, pts, count)
        with path.open('xb') as f:
            np.savez_compressed(f, landmarks=digest, **fitted)
    return count, len(valid)-count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'split', 'landmarks', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()
    cv2.ipp.setUseIPP(False)
    infer = opening.runner(args.landmarks, not args.cpu)
    split = json.loads(args.split.read_text(encoding='utf-8-sig'))
    if set(split.get('test', [])) & set(split['train']):
        parser.error("Overlapping training and evaluation split")
    print(train(samples(args.archive, split['train'], infer), args.output, args.landmarks))


if __name__ == '__main__':
    main()
