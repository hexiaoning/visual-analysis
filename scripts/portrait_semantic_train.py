"""Build a local expression model from a disjoint list of aligned training portraits."""
import argparse
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np

import portrait_semantic_fit as fit


def build(archive, split, landmark_model, generator, *, count=128, cpu=False, appearance=False):
    import openvino as ov

    train = split['train']
    if (not isinstance(train, list) or not all(isinstance(k, str) for k in train)
            or len(set(train)) != len(train) or set(train).intersection(split.get('test', []))
            or not 36 <= count <= len(train)):
        raise ValueError("Provide distinct training files, disjoint from test")
    names = np.random.default_rng(349650).permutation(train).tolist()
    with zipfile.ZipFile(archive) as z:
        def read(name):
            pic = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR)
            if pic is None or pic.shape != (512, 512, 3):
                raise ValueError("Expected aligned 512px training portraits")
            return pic

        for device in (['CPU'] if cpu else ['GPU', 'CPU']):
            try:
                lm = ov.Core().compile_model(str(landmark_model), device, dict(
                    PERFORMANCE_HINT='LATENCY', INFERENCE_PRECISION_HINT='f32'))
                kwargs = {}
                if appearance:
                    import portrait_appearance_controls as controls
                    kwargs.update(describe=controls.predictors, regress=controls.weights)
                encode, devices = fit.encoder(generator, device, include_fine=appearance)
                slopes, accepted, _ = fit.train(read, names, lambda x: lm(x)[0], encode, count, **kwargs)
                return slopes, dict(files=accepted, geometry=lm.get_property('EXECUTION_DEVICES'),
                                    generator=devices)
            except RuntimeError:
                if device == 'CPU':
                    raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path, help='Local ZIP of aligned 512px images')
    parser.add_argument('split', type=Path, help='JSON with train and optional test arrays of ZIP member names')
    parser.add_argument('output', type=Path, help='New NPZ file')
    parser.add_argument('--landmarks', required=True, type=Path)
    parser.add_argument('--gfpgan', required=True, type=Path)
    parser.add_argument('--count', type=int, default=128)
    parser.add_argument('--appearance', action='store_true', help='Train appearance rather than expression controls')
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    cv2.setNumThreads(1)
    cv2.ipp.setUseIPP(False)
    split = json.loads(args.split.read_text('utf-8-sig'))
    slopes, record = build(args.archive, split, args.landmarks, args.gfpgan, count=args.count,
                           cpu=args.cpu, appearance=args.appearance)
    with args.output.open('xb') as f:
        prefix = 'a' if args.appearance else 'd'
        np.savez(f, **{f'{prefix}{i}': a for i, a in enumerate(slopes)})
    print(json.dumps(record, ensure_ascii=True))


if __name__ == '__main__':
    main()
