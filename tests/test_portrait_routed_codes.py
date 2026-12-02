import numpy as np
import pytest

from portrait_routed_codes import routed_portrait_logits


def test_route_isolates_parts_and_retains_shared_preprocessing():
    raw = np.arange(12, dtype=np.float32).reshape(4, 3)
    neutral = raw + 2
    eye = neutral + 4
    mouth = neutral - 6
    masks = np.array([[1, 0, .25, 0], [0, 1, .5, 0]], dtype=np.float32)
    result = routed_portrait_logits(raw, neutral, [eye, mouth], masks, strength=1.)
    np.testing.assert_array_equal(result[0], eye[0])
    np.testing.assert_array_equal(result[1], mouth[1])
    np.testing.assert_array_equal(result[2], raw[2]-.5)
    np.testing.assert_array_equal(result[3], raw[3])


def test_same_proposal_reduces_to_common_mask_and_invalid_overlap_fails():
    raw = np.array([[2., 4.], [5., 1.]])
    neutral = raw-1
    proposal = raw+3
    masks = np.array([[.6, .3], [.4, .0]])
    corrected = routed_portrait_logits(raw, neutral, [proposal, proposal], masks)
    np.testing.assert_allclose(corrected, raw+.88*masks.sum(axis=0)[:, None]*(proposal-raw), rtol=1.e-6)
    with pytest.raises(ValueError, match="support total"):
        routed_portrait_logits(raw, neutral, [proposal, proposal], masks+.1)
