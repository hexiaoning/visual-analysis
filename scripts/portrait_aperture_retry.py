"""Retry smaller optical supports when the blind stationary fit abstains.

The ordered radii apply to a 96x96 observation after face alignment. This is
an alternative camera hypothesis. Passing replay at this resolution does not
identify the camera that recorded the source photograph.
"""
from dataclasses import replace

import numpy as np

if __package__:
    from . import portrait_stationary_refine as refine
else:
    import portrait_stationary_refine as refine


RADII = (1.28, 1.12, 1., .85, .72, .65)


def retry(raw, make_proposal, compare, gate):
    """Test widest to narrowest, keeping all checks within one camera.

    Call only after the primary selector abstains. The callback receives
    (index, radius). The returned selection uses that index into RADII.
    """
    if (raw.shape != (96, 96, 3) or raw.dtype != np.uint8
            or not np.isfinite(gate) or gate <= 0):
        raise ValueError("Expected a 96x96 byte image and positive threshold")
    for index, radius in enumerate(RADII):
        proposal = make_proposal(index, radius)
        if proposal.family != "disk":
            raise ValueError("Expected a disk proposal")
        selected = refine.select(raw, [proposal], compare, gate)
        if selected is not None:
            return replace(selected, camera=index)
    return None
