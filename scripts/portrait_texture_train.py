"""Collect aligned grayscale training crops for conditional local texture sampling."""
import argparse
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np


def crop(image):
    if image is None or image.dtype != np.uint8 or image.shape != (512, 512, 3):
        raise ValueError("Expected an aligned 512px face")
    gray = cv2.cvtColor(image[128:448, 96:416], cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (160, 160), interpolation=cv2.INTER_AREA)


def collect(archive, names, output):
    if len(names) != len(set(names)) or len(names) < 16:
        raise ValueError("Expected at least 16 distinct training filenames")
    samples = np.empty((len(names), 160, 160), np.uint8)
    with zipfile.ZipFile(archive) as z:
        for j, name in enumerate(names):
            samples[j] = crop(cv2.imdecode(np.frombuffer(z.read(name), np.uint8), 1))
    with output.open('xb') as stream:
        np.save(stream, samples, allow_pickle=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'split', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ipp.setUseIPP(False)
    names = json.loads(args.split.read_text('utf-8-sig'))['train']
    collect(args.archive, names, args.output)


if __name__ == '__main__':
    main()
