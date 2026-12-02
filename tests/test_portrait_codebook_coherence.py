from itertools import product

import numpy as np
import pytest

from portrait_codebook_coherence import integer_min_cut, coherent_codebook_labels


def test_cut_matches_full_enumeration_on_small_lattices():
    rng = np.random.default_rng(91)
    states = np.asarray(list(product((False, True), repeat=6)))
    layout = [(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5)]
    for _ in range(32):
        benefits = rng.integers(-7, 8, size=6)
        edges = [(a, b, cost) for (a, b), cost in zip(layout, rng.integers(0, 8, len(layout)), strict=True)]
        energies = -(states @ benefits)
        for a, b, cost in edges:
            energies += (states[:, a] != states[:, b]) * cost
        chosen = integer_min_cut(benefits, edges)
        assert np.sum(chosen * -benefits) + sum(cost for a, b, cost in edges if chosen[a] != chosen[b]) == energies.min()


def test_coherent_control_has_same_count_and_respects_inactive_sites():
    reward = np.array([[3., 2., 12.], [0., 0., 2.4]])
    active = np.array([[True, True, False], [False, False, True]])
    horizontal = np.ones((2, 2))
    vertical = np.ones((1, 3))
    chosen, control = coherent_codebook_labels(reward, active, horizontal, vertical, 2)
    assert chosen.sum() == control.sum() == 2
    assert not np.any(chosen & ~active) and not np.any(control & ~active)
    assert not np.array_equal(chosen, control)
    with pytest.raises(ValueError, match="target"):
        coherent_codebook_labels(reward, active, horizontal, vertical, 6)


def test_cut_empty_and_full_limits():
    problem = np.ones((1, 2))
    for target in (0, 2):
        labels, control = coherent_codebook_labels(problem, problem > 0, np.ones((1, 1)), np.zeros((0, 2)), target)
        assert labels.sum() == control.sum() == target
