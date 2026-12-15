"""Collect local greyscale training data for offline band-pass registration."""
import argparse
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np


def collect(archive, names, output):
    if len(names) < 16 or len(set(names)) != len(names):
        raise ValueError("Expected at least sixteen distinct training files")
    with zipfile.ZipFile(archive) as z:
        if not set(names).issubset(z.namelist()):
            raise ValueError("Missing training images")
        with output.open('xb') as f:
            # Write contiguous rows without keeping the full bank in memory.
            np.lib.format.write_array_header_1_0(f, dict(descr='|u1', fortran_order=False,
                                                         shape=(len(names), 320, 320)))
            for name in names:
                pic = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR)
                if pic is None or pic.shape != (512, 512, 3):
                    raise ValueError("Expected aligned 512px training portraits")
                f.write(cv2.cvtColor(pic[128:448, 96:416], cv2.COLOR_BGR2GRAY).tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('archive', 'split', 'output'):
        parser.add_argument('--'+field, type=Path, required=True)
    args = parser.parse_args()
    split = json.loads(args.split.read_text(encoding='utf-8-sig'))
    if set(split['train']) & set(split.get('test', [])):
        parser.error("Overlapping training and evaluation split")
    collect(args.archive, split['train'], args.output)


if __name__ == '__main__':
    main()
