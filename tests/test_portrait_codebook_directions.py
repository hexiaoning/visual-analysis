import numpy as np

from portrait_codebook_directions import directional_codebook_choices


def test_directions_use_the_same_budget_without_changing_inactive_tokens():
    logits = np.array([[4., 3.9, 3.8], [4., 3.8, 3.9], [4., 3.9, 3.8], [4., 3.9, 3.8]])
    codebook = np.array([[0., 0.], [2., 0.], [-2., 0.]])
    mask = np.array([True, True, True, False])
    base, variants = directional_codebook_choices(logits, codebook, mask, edits=2, alternatives=3, directions=1)
    np.testing.assert_array_equal(base, 0)
    for result in variants.values():
        assert np.count_nonzero(base != result) == 2
        assert result[-1] == base[-1]
    assert np.all(variants["axis-1-+1"][variants["axis-1-+1"] != 0] == 1)
    assert np.all(variants["axis-1--1"][variants["axis-1--1"] != 0] == 2)
