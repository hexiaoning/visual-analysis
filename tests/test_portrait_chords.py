import unittest

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from portrait_chords import Chords, chord_loss


@unittest.skipUnless(torch is not None, "optional training dependency")
class ChordTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(890)
        self.x = torch.rand(2, 1, 40, 36)*255
        self.y = Chords()(self.x)
        self.t = torch.rand(2, 4, 40, 36)*255

    def test_pair_means(self):
        self.assertEqual(self.y.shape, (2, 5, 40, 36))
        for k in (1, 3):
            torch.testing.assert_close(self.y[:, k:k+2].mean(1), self.y[:, 0],
                                       atol=3.1e-5, rtol=0)

    def test_sign_symmetry(self):
        reverse = self.t.clone()
        reverse[0] = reverse[0, [3, 1, 2, 0]]
        reverse[1] = reverse[1, [0, 2, 1, 3]]
        torch.testing.assert_close(chord_loss(self.y, self.t), chord_loss(self.y, reverse))

    def test_flat_patch(self):
        x = torch.zeros_like(self.y, requires_grad=True)
        loss = chord_loss(x, torch.zeros_like(self.t))
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_correct_directions_beat_collapse(self):
        t = self.y[:, [1, 3, 4, 2]].detach()
        self.assertLess(chord_loss(self.y, t), chord_loss(self.y[:, :1].expand_as(self.y), t))

    def test_shape(self):
        for y in [self.y[:, :4], self.y[..., :20]]:
            with self.assertRaises(ValueError):
                chord_loss(y, y[:, :4])
