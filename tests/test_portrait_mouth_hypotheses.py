import numpy as np
import pytest

from portrait_mouth_hypotheses import expression_shortlist, mouth_donor_frame, mouth_expression


def points():
    marks = np.zeros((98, 2))
    marks[60:68] = (31., 29.)
    marks[68:76] = (74., 29.)
    phase = np.arange(12) * np.pi / 6
    marks[76:88] = np.column_stack((54. - 12. * np.cos(phase), 66. + 4. * np.sin(phase)
                                    + 2. * np.sin(phase)**2))
    phase = np.arange(8) * np.pi / 4
    marks[88:96] = np.column_stack((54. - 9. * np.cos(phase), 66. + 2. * np.sin(phase)))
    return marks


def test_mouth_profile_and_donor_frame_keep_the_donors_expression():
    marks = points()
    angle = .12
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    target = marks @ rotation.T * 1.1 + [12., -7.]
    np.testing.assert_allclose(mouth_expression(marks), mouth_expression(target), atol=1.e-12)
    target[76:96, 1] += 8.
    target[88:96, 1] = target[88:96, 1].mean()
    fit = mouth_donor_frame(marks, target)
    moved = marks @ fit[:, :2].T + fit[:, 2]
    np.testing.assert_allclose(moved[76:88].mean(axis=0), target[76:88].mean(axis=0))
    np.testing.assert_allclose(mouth_expression(moved), mouth_expression(marks), atol=1.e-12)
    assert mouth_expression(moved)[0] > mouth_expression(target)[0]


def test_expression_shortlist_reserves_one_place_per_available_cell():
    pair = np.array([(a, b) for a in (.05, .12, .28) for b in (-.03, .04)])
    values = np.repeat(pair, 3, axis=0)
    nearest, diverse, labels = expression_shortlist(np.arange(len(values)), values)
    np.testing.assert_array_equal(nearest, np.arange(6))
    assert len(set(labels[nearest])) == 2
    assert sorted(labels[diverse]) == list(range(6))

    nearest, diverse, labels = expression_shortlist(np.zeros(8), np.zeros((8, 2)))
    np.testing.assert_array_equal(nearest, np.arange(6))
    np.testing.assert_array_equal(diverse, nearest)
    with pytest.raises(ValueError, match="six or more"):
        expression_shortlist(np.zeros(5), np.zeros((5, 2)))
