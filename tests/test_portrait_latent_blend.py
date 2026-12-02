import numpy as np

from portrait_latent_blend import fit_latent_blend


def test_fit_latent_blend_uses_a_subface_for_a_target_outside_the_hull():
    rows = np.array([[0., 0.], [2., 0.], [0., 2.]])
    np.testing.assert_allclose(fit_latent_blend(rows, [1., -3.]), [.5, .5, 0.], atol=1.e-7)


def test_fit_latent_blend_splits_duplicate_descriptors():
    rows = np.array([[0., 0.], [0., 0.], [1., 0.]])
    weights = fit_latent_blend(rows, [0., 0.])
    np.testing.assert_allclose(weights, [.5, .5, 0.], atol=1.e-6)
    np.testing.assert_allclose(weights.sum(), 1.)
