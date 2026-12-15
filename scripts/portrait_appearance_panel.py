"""Make an offline, blinded comparison of every reference with a frozen candidate set."""
import base64
import hashlib
import json
from pathlib import Path
import random

import cv2
import numpy as np


def prepare(groups, seed):
    """One page per possible reference. Show every kept image, hiding method and score."""
    rng = random.Random(seed)
    photos, items, seen = {}, [], set()

    def photo(pic):
        if not isinstance(pic, np.ndarray) or pic.shape != (512, 512, 3) or pic.dtype != np.uint8:
            raise ValueError("Expected aligned 512px BGR8 pixels")
        key = hashlib.sha256(pic.tobytes()).hexdigest()
        if key not in photos:
            # The same crop and encoding are used for both sides of every comparison.
            ok, jpg = cv2.imencode('.jpg', pic[86:470, 64:448], [cv2.IMWRITE_JPEG_QUALITY, 96])
            if not ok:
                raise OSError("Cannot encode review image")
            photos[key] = 'data:image/jpeg;base64,'+base64.b64encode(jpg).decode('ascii')
        return key

    for observation, refs, candidates in groups:
        if observation in seen or not refs or not candidates:
            raise ValueError("Expected unique observations, references and candidates")
        seen.add(observation)
        ids = [photo(pic) for pic in candidates]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate candidate")
        for reference in refs:
            rng.shuffle(ids)
            items.append(dict(input=observation, reference=photo(reference), choices=ids.copy()))
    if not items:
        raise ValueError("Empty comparison")
    rng.shuffle(items)
    return dict(items=items, photos=photos)


def write(groups, output, *, seed):
    template = Path(__file__).with_suffix('.html').read_text(encoding='utf8')
    data = json.dumps(prepare(groups, seed), ensure_ascii=True, allow_nan=False)
    with output.open('x', encoding='utf8') as file:
        file.write(template.replace('/*PAYLOAD*/', data.replace('<', r'\u003c')))
