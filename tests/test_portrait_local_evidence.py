from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from portrait_local_evidence import heldout_color_edges


def test_heldout_score_prefers_observed_color_and_signed_edges_after_exposure_fit():
    y, x = np.indices((16, 16))
    source = np.stack((30 + 5 * x + 2 * y, 60 + 2 * x + 4 * y, 22 + 6 * x + 3 * y), axis=-1)
    raw = np.rint(source * [1.19, .86, 1.12] + [14, -5, 21]).astype(np.uint8)
    distractor = source.copy()
    distractor[4:12, 4:12] = source[4:12, 4:12][:, ::-1]
    support = np.zeros((16, 16), np.float64)
    support[4:12, 4:12] = 1.
    costs = heldout_color_edges(raw, [source, distractor], support, 1 - support)
    assert costs[0].max() < .5
    assert np.all(costs[1] > costs[0] + 3.)


def test_no_reliable_context_or_adjacent_held_pixels_has_finite_costs():
    raw = np.zeros((4, 4, 3), np.uint8)
    support = np.zeros((4, 4), np.float32)
    support[1, 1] = 1.
    held = np.stack((raw, np.full_like(raw, 13)))
    cost = heldout_color_edges(raw, held, support, np.ones_like(support))
    np.testing.assert_array_equal(cost, [[0., 0.], [12.5, 0.]])
    with pytest.raises(ValueError, match="matching finite BGR"):
        heldout_color_edges(raw, held, support * 0., support)
