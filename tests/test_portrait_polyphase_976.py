import unittest

import numpy as np

from portrait_polyphase_976 import phase_average, compile_polyphase


class PolyphaseTest(unittest.TestCase):
    def test_realignment_at_edges(self):
        x = np.arange(96, dtype='f').reshape(1, 1, 8, 12)
        result = phase_average(lambda args: [np.repeat(args[0], 5, 1)], x)
        np.testing.assert_array_equal(result, np.repeat(x[0], 5, 0))

    def test_cancel_periodic_error(self):
        x = np.zeros((1, 1, 6, 6), 'f')
        alternating = np.tile(np.array([[1, -3], [4, -2]], 'f'), (1, 5, 3, 3))
        out = phase_average(lambda _: [alternating], x)
        np.testing.assert_array_equal(out[:, 1:, 1:], 0)
        np.testing.assert_array_equal(out[:, 0, 0], 1)

    def test_channel_order(self):
        params = {}
        for i in range(5):
            w = np.zeros((20 if i == 4 else 4, 4, 3, 3), 'f')
            for n in range(len(w)):
                w[n, n % 4, 1, 1] = 1
            params[f'{2*i}.weight'] = w
            params[f'{2*i}.bias'] = np.zeros(len(w), 'f')
        net = compile_polyphase(params, size=12)
        x = np.arange(144, dtype='f').reshape(1, 1, 12, 12)
        np.testing.assert_array_equal(net([x])[0], np.repeat(x, 5, 1))

    def test_reject_odd(self):
        with self.assertRaises(ValueError):
            compile_polyphase({}, size=15)