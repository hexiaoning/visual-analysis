import numpy as np
import pytest

from portrait_sensor_registration import fit_sensor_registration


@pytest.mark.parametrize("exact", [False, True])
def test_fold_registration_recovers_color_rescaled_shift(exact):
    y, x = np.indices((32, 32), dtype=np.float64)
    img = lambda xx, yy: .42 + .14*np.sin(.30*xx) + .13*np.cos(.27*yy) + .08*np.sin(.19*xx+.28*yy)
    source = img(x, y)
    moved = .84*img(x + .63, y - .39) + .06
    use = np.ones_like(source)
    use[[0, -1]] = 0.
    use[:, [0, -1]] = 0.
    def measured(field):
        return img(x + field[..., 0], y + field[..., 1])

    for output in fit_sensor_registration(moved, source, use, local=False, measured=measured if exact else None):
        central = output["field"][5:-5,5:-5].mean(axis=(0,1))
        np.testing.assert_allclose(central, [.63,-.39], atol=.12)
        assert output["held_after"] < .16*output["held_before"]


def test_registration_identical_and_unobserved_fold():
    x = np.arange(64, dtype=float).reshape(8,8)/64
    for output in fit_sensor_registration(x, x, x*0+1., local=True):
        assert np.count_nonzero(output["field"]) == 0
    weights = np.zeros_like(x)
    weights[0,0] = 1.
    with pytest.raises(ValueError, match="each sensor fold"):
        fit_sensor_registration(x, x, weights, local=False)
