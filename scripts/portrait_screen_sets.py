"""Offline research report. The HTML embeds local observations and hypotheses."""
import argparse
import base64
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from portrait_recurrent_grid import generate
from portrait_regional_variants import assemble
from portrait_screen_alignment import align_screen
from portrait_screen_hypotheses import replay


def _picture(image):
    ok, buf = cv2.imencode('.png', image)
    if not ok:
        raise ValueError("Cannot encode study image")
    return "data:image/png;base64," + base64.b64encode(buf).decode('ascii')


def study(image, align, predict):
    """Process one input independently. Labels and other images never guide selection."""
    crop, _ = align_screen(image, align)
    rows = list(generate(crop, predict))
    return compose(crop, [x[1] for x in rows])


def compose(crop, views):
    selected, log = assemble(crop, views)
    candidates = []
    for route, pixels, stats in selected:
        blurred, scores = replay(crop, pixels)
        candidates.append(dict(route=route, photo=_picture(pixels), replay=_picture(blurred),
                               digest=hashlib.sha256(pixels.tobytes()).hexdigest(),
                               support=stats['local'], mean=stats['mean'], **scores))
    return dict(raw=_picture(crop), rows=candidates,
                tested=len(selected)+log['rejected']+len(log['suppressed']))


def report(studies, target):
    data = json.dumps(studies, ensure_ascii=True, separators=(',', ':'), allow_nan=False)
    page = Path(__file__).with_suffix('.html').read_text(encoding='utf8')
    with Path(target).open('x', encoding='utf8') as stream:
        stream.write(page.replace('__STUDIES__', data.replace('<', '\\u003c')))


def run(sources, models, target, *, shared=False, localized=False):
    from restore_portrait_set import align, restore, session

    if shared or localized:
        from functools import partial
        from portrait_shared_appearance import study as shared_study
        analyze = partial(shared_study, localized=localized)
    else:
        analyze = study
    cv2.setNumThreads(1)
    cv2.ipp.setUseIPP(False)
    net = session(models / "gfpgan-v1.4-fp32.onnx")
    studies = []
    for path in sources:
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 1)
        if image is None:
            raise ValueError(f"Cannot decode {path}")
        studies.append(analyze(image, lambda x: align(x, models), lambda x: restore(net, x)))
    report(studies, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--shared", action="store_true",
                        help="Compare complete generated faces with common contour correction")
    parser.add_argument("--localized", action="store_true",
                        help="Also evaluate supported local feature transfers within the shared set")
    parser.add_argument("sources", nargs="+", type=Path)
    args = parser.parse_args()
    run(args.sources, args.models, args.output, shared=args.shared, localized=args.localized)
