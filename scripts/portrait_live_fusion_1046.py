"""Generate a single-image fusion bank without archived image predictions."""
import cv2
import numpy as np

from portrait_appearance_audit_1045 import fallback, generate
from portrait_camera_979 import condition, screen_route
from portrait_exposure_replay_1038 import screen
from portrait_joint_screen_1040 import adaptive, consolidate, restore_contrast, select_candidates
from portrait_paired_ridge_1014 import tone
from portrait_ridge_1013 import variants
from portrait_shape_veto_1043 import filter_links


def pool(raw, decode):
    if raw.shape != (512, 512, 3) or raw.dtype != np.uint8:
        raise ValueError('expected a single aligned BGR8 face')
    clean, _, striped = screen_route(raw)
    direct = decode(condition(clean, False))
    mirror = cv2.flip(decode(cv2.flip(condition(clean, True), 1)), 1)
    first, second = [variants(clean, p, screen=striped) for p in (direct, mirror)]
    prior = first[3]
    estimates = [first[0], tone(clean, first[2]), second[3], tone(clean, second[2])]
    modes = consolidate(prior, estimates)
    # Retain fixed slot indices even if the two hypotheses collapse.
    if len(modes) == 1:
        modes = np.repeat(modes, 3, axis=0)
    return np.stack([prior, *modes, restore_contrast(prior, modes[0])]), second[3]


def infer(raw, decode, calibration, detect):
    bank, mirror = pool(raw, decode)
    fusion, main = adaptive(raw, bank, calibration, detect)
    main['links'] = filter_links(fusion, main['links'], .16)
    main['joint'] = select_candidates(main, maximize_coverage=True)
    contour = generate(raw, bank[0])
    edge = screen(raw, contour, calibration, detect, shape_cutoff=.16)
    name, ids = fallback(main, edge)
    selected = [j if name == 'fusion' else 5+j for j in ids]
    # Try a genuinely separate decoder hypothesis only after the route is fixed.
    frames = np.stack([*fusion, *contour, mirror])
    options = selected + [11]
    check = screen(raw, frames[options], calibration, detect, shape_cutoff=.16)
    if not selected or len(check['ids']) > len(selected):
        selected = [options[j] for j in check['ids']]
    return frames, dict(main=main, edge=edge, name=name, route=ids,
                        options=options, check=check, ids=selected)