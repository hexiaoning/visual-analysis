"""Fit the offline shape models using the training filenames of a paired split."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np

import portrait_shape_statistics as statistics


def collect(archive, names, landmarks):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(landmarks), sess_options=options, providers=['CPUExecutionProvider'])

    def infer(blob):
        return session.run(['landmarks'], {'pixels': blob})[0]

    if len(set(names)) != len(names):
        raise ValueError("Duplicate training filename")
    with zipfile.ZipFile(archive) as z:
        for name in names:
            image = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), 1)
            if image is None:
                raise ValueError(f"Cannot decode {name}")
            yield statistics.locate(image, infer), cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA)


def fit_and_write(samples, output, landmarks):
    output.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(landmarks.read_bytes()).hexdigest()
    valid = []
    for pts, raw in samples:
        try:
            statistics.frame(pts)
        except ValueError:
            continue
        valid.append((pts, raw))
    n_train = int(.8*len(valid))
    if n_train < 16 or len(valid)-n_train < 8:
        raise ValueError("Insufficient valid training or calibration faces")
    points, inputs = zip(*valid)
    paths = {side: output/f'shape-{side}.npz' for side in (16, 32)}
    if any(f.exists() for f in paths.values()):
        raise FileExistsError("Shape statistics already present")
    for side, path in paths.items():
        observations = [cv2.resize(x, (side, side), interpolation=cv2.INTER_AREA) for x in inputs]
        model = statistics.fit(observations, points, n_train)
        with path.open('xb') as stream:
            np.savez_compressed(stream, side=side, landmarks=digest, **model)
    return n_train, len(valid)-n_train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'split', 'landmarks', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ipp.setUseIPP(False)
    names = json.loads(args.split.read_text('utf-8-sig'))['train']
    samples = collect(args.archive, names, args.landmarks)
    train, calibration = fit_and_write(samples, args.output, args.landmarks)
    print(json.dumps(dict(train=train, calibration=calibration, excluded=len(names)-train-calibration)))


if __name__ == '__main__':
    main()
