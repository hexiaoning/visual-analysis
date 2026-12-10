from unittest import TestCase

import numpy as np
from portrait_spectral_consensus import spectral_consensus


class PortraitSpectralConsensusTest(TestCase):
    def test_identical_sources_reconstruct_through_every_window(self):
        image = np.random.default_rng(17).uniform(0, 255, size=(23, 29, 3)).astype(np.float32)
        anchors = np.stack([image, image])
        for mode in ("complex", "phase", "amplitude", "phase-advanced", "phase-delayed"):
            with self.subTest(mode=mode):
                projected = spectral_consensus(anchors, 1, lambda y, x: np.ones((2, 16, 16)), mode, size=16)
                np.testing.assert_allclose(projected, image, atol=0.0001)

    def test_complex_transport_depends_on_camera_transfer_but_preserves_constant_channels(self):
        owner = np.full((26, 35, 3), 80, dtype=np.float32)
        donor = owner.copy()
        donor[..., 0] += np.float32(18) * np.where(np.arange(owner.shape[1]) % 2, 1, -1)
        inverse = np.stack((owner, donor))
        held = spectral_consensus(inverse, 0, lambda y, x: np.stack([np.ones((16, 16)), np.zeros((16, 16))]),
                                  "complex", size=16)
        swapped = spectral_consensus(inverse, 0, lambda y, x: np.stack([np.zeros((16, 16)), np.ones((16, 16))]),
                                     "complex", size=16)
        self.assertGreater(np.std(swapped[..., 0]), 5*np.std(held[..., 0]))
        np.testing.assert_allclose(swapped[..., 1:], owner[..., 1:], atol=1e-5)

    def test_opposite_phase_preferences_produce_distinct_whole_images(self):
        x = np.arange(33, dtype=np.float32)[None, :, None]
        slope = np.arange(21, dtype=np.float32)[:, None, None]
        phases = [np.broadcast_to(120 + 14*np.sin(1.2*x+0.25*slope+shift), (21, 33, 3))
                  for shift in (0, 1, -1)]
        transfer = lambda y, x: np.full((3, 16, 16), 0.2)
        advance = spectral_consensus(phases, 0, transfer, "phase-advanced", size=16)
        delay = spectral_consensus(phases, 0, transfer, "phase-delayed", size=16)
        self.assertGreater(float(np.mean(np.abs(advance-delay))), 1.0)
