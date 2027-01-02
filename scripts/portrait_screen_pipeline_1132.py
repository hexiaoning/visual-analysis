"""Single-crop offline comparison. Training and evaluation are separate."""
import cv2
import numpy as np

from portrait_complement_1117 import select
from portrait_display_probes_1115 import assess
from portrait_screen_carriers_1131 import condition, remove_lines, restore


def prepare_crop(image):
    clean = condition(image)[0]
    return cv2.resize(clean, (128, 128), interpolation=cv2.INTER_AREA)


def augment(image, original, prepared, generate, calibration, detect, vectors):
    if (original.shape != (2, 512, 512, 3) or original.dtype != np.uint8
            or prepared.shape != (512, 512, 3) or prepared.dtype != np.uint8):
        raise ValueError('invalid BGR crop or baseline')
    clean = condition(image)[0]
    extra = remove_lines(generate(prepared))
    pool = np.stack([*original, extra])
    report = assess(image, clean, pool, calibration, detect, vectors)
    report['ids'] = select(report)
    return pool, report


def candidates(image, decode, generate, calibration, detect, vectors):
    """The decoder accepts one 128-square BGR8 input and returns a 512-square crop."""
    prepared = decode(prepare_crop(image))
    original, _ = restore(image, generate, calibration, detect, vectors)
    pool, report = augment(image, original, prepared, generate, calibration, detect, vectors)
    return pool[report['ids']], report