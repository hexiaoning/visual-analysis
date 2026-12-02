import numpy as np
import pytest

from portrait_response_directions import response_directions


def test_ratio_maximizes_regularized_quotient_against_a_dense_circle():
    look = np.array([[3., 1.], [.2, 1.7]])
    camera = np.array([[2., 3.], [4., -1.]])
    angles = np.linspace(0., 2. * np.pi, 20001)
    circle = np.stack([np.cos(angles), np.sin(angles)])

    def quotient(coefficients):
        a = np.square(look @ coefficients).sum(axis=0)
        b = np.square(camera @ coefficients).sum(axis=0)
        return a / (b + .25 * np.square(camera).sum() / 2)

    selected = response_directions(look, camera)
    assert len(selected) == 3
    assert all(np.isclose(np.linalg.norm(v), 1.) for v in selected.values())
    assert not np.allclose(selected["ratio"], selected["appearance"])
    assert not np.allclose(selected["ratio"], selected["sensor"])
    assert quotient(selected["ratio"]) >= quotient(circle).max() - 1.e-12


def test_sensor_zero_reduces_ratio_to_maximum_appearance():
    result = response_directions(np.diag([1., 2.]), np.zeros((3, 2)))
    np.testing.assert_allclose(result["ratio"], result["appearance"])
    with pytest.raises(ValueError, match="matching columns"):
        response_directions(np.eye(3), np.eye(2))
