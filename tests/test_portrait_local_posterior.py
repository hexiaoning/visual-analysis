"""Photometric, ordering and registration checks for paired optical corrections."""
import unittest

import numpy as np
import torch

from scripts import portrait_local_posterior as posterior


class LocalPosteriorTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(29071)
        self.image = self.rng.random((24, 24, 3), dtype=np.float32)
        self.kernel = np.ones((3, 3), np.float32) / 9.

    def test_symmetries_return_to_input_coordinates(self):
        def identity(x):
            return x, -x
        y, delta = posterior.align(self.image, identity)
        np.testing.assert_array_equal(y, np.stack([self.image]*8))
        np.testing.assert_array_equal(delta, -y)

    def test_reject_missing_or_unregistered_views(self):
        with self.assertRaises(ValueError):
            posterior.align(self.image, lambda x: (x[:3], x))
        with self.assertRaises(ValueError):
            posterior.align(self.image[1:], lambda x: (x, x))

    def test_swapped_branches_do_not_cancel(self):
        ensemble = np.stack([self.image,-self.image]*4)
        np.testing.assert_array_equal(ensemble.mean(axis=0), 0.)
        aligned = posterior.align_unordered(ensemble)
        np.testing.assert_allclose(aligned, self.image, atol=1.e-6)
        np.testing.assert_allclose(posterior.align_unordered(-ensemble), -aligned, atol=1.e-6)

    def test_orthogonal_patch_fallback_and_zero(self):
        x = np.zeros((2, 24, 24, 3), np.float32)
        np.testing.assert_array_equal(posterior.align_unordered(x), 0.)
        x[0, :8] = 1.
        x[1, -8:] = -.5
        aligned = posterior.align_unordered(x, sigma=.75)
        np.testing.assert_allclose(aligned[:8], 1.)
        np.testing.assert_allclose(aligned[-8:], -.5)

    def test_identity_aperture_damps_all_modes_equally(self):
        x = posterior.hidden(self.image, np.ones((1,1), np.float32), ridge=.25)
        np.testing.assert_allclose(x, self.image*.2, atol=2.e-6)

    def test_weak_horizontal_mode_is_preserved(self):
        kernel = np.float32([[.25, .50, .25]])
        grating = np.ones_like(self.image)
        grating[:, ::2] = -1.
        np.testing.assert_allclose(posterior.hidden(grating, kernel), grating, atol=2.e-6)

    def test_invalid_fields_and_kernel(self):
        for invalid in [self.image, self.image[None]*np.nan, self.image[None, :, :, :2]]:
            with self.assertRaises(ValueError):
                posterior.align_unordered(invalid)
        for kernel in [np.full((2,2), .25), self.kernel*0., self.kernel*np.nan]:
            with self.assertRaises(ValueError):
                posterior.hidden(self.image, kernel)

    def test_training_is_invariant_to_reference_order(self):
        x = torch.from_numpy(self.image).permute(2,0,1)[None]
        center = x.clone().requires_grad_()
        offset = torch.flip(x, [2]).requires_grad_()
        targets = (x+.3, x-.7)
        for local in (False, True):
            objective = posterior.paired_loss((center, offset), targets, local=local)
            swapped = posterior.paired_loss((center, offset), targets[::-1], local=local)
            torch.testing.assert_close(objective, swapped)
            objective.backward()
            self.assertTrue(torch.isfinite(center.grad).all())
            self.assertTrue(torch.isfinite(offset.grad).all())

    def test_proposals_share_the_same_center(self):
        def zero(x):
            return x[:, :3]*0., x[:, :3]*0.
        def correction(x):
            return np.full_like(x, .02)
        args = zero, self.image, self.image, self.image, self.kernel, correction, self.image*.01
        middle, lower, upper = posterior.predict(*args, paired=True)
        np.testing.assert_allclose(middle, self.image+.015, atol=1.e-7)
        np.testing.assert_allclose(lower+upper, middle*2., atol=2.e-7)
        single, = posterior.predict(*args)
        np.testing.assert_array_equal(single, middle)
        self.assertGreater(np.max(upper-lower), .01)


if __name__ == '__main__':
    unittest.main()
