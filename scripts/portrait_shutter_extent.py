"""Consider neighboring shutter extents when the original endpoints fail selection."""
import numpy as np
import portrait_shared_appearance as shared
import portrait_shutter_detail as detail
from portrait_screen_hypotheses import _bytes, _check


def supplement(raw, pictures, existing):
    _check(raw)
    if len(pictures) != 4:
        raise ValueError('Expected four temporal views')
    for p in pictures:
        _check(p)
    rows = list(existing)
    if not rows or len(rows) >= 4:
        return rows
    original = float(shared.band(raw, (.65, 2.2))[180:399, 134:376].std())
    # Scale deviations about the trapezoidal exposure so their weighted mean
    # stays unchanged, up to clipping and rounding.
    stack = np.array(pictures, dtype=np.float32)
    center = (stack[0]+2*stack[1]+2*stack[2]+stack[3])/6.
    for scale in (.78, 1.35):
        sequence = _bytes(center+scale*(stack-center))
        for end, middle in ((0, 1), (3, 2)):
            if len(rows) == 4:
                return rows
            if any(i in (40+end, 60+end) for i, _, _ in rows):
                continue
            photo = detail.recover(sequence[end], sequence[middle])
            if not all(detail.different(pic, photo) and detail.different(photo, pic)
                       for _, pic, _ in rows):
                continue
            m = detail.assess(raw, sequence, end, photo, original)
            if m is not None:
                seq = list(sequence)
                seq[end] = photo
                m['exposure'] = _bytes(np.average(seq, axis=0, weights=[1, 2, 2, 1]))
                m['spread_factor'] = scale
                rows.append((60+end, photo, m))
    return rows
