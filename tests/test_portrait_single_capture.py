import unittest
from unittest.mock import patch
import numpy as np
import portrait_single_capture as single


class SingleCapture(unittest.TestCase):
    def setUp(self):
        self.q = np.full((512, 512, 3), 110, np.uint8)
        self.r = dict(ids=[2, 0], edges=(~np.eye(3, dtype=bool)).tolist(),
                      diagnostics=[dict(eligible=True) for _ in range(3)])

    def test_input_validation(self):
        for bad in (self.q[:32], self.q.astype(float), self.q[:, :, 1]):
            with self.assertRaises(ValueError):
                single.prepare(bad)

    def test_normal_and_red_guides(self):
        for bgr, tag in (((110, 110, 110), 'balanced'), ((0, 0, 150), 'matte')):
            self.q[:] = bgr
            observed, x, code = single.prepare(self.q)
            self.assertEqual(code, tag)
            self.assertEqual(observed.shape, self.q.shape)
            self.assertEqual(x.shape, (32, 32, 3))
            self.assertEqual(x.dtype, np.uint8)

    def test_reject_mixed_inputs(self):
        with self.assertRaisesRegex(ValueError, 'Unrelated thumbnail'):
            single.predict(self.q, lambda _: ([(None, self.q)]*2, self.r), None)

    def test_invalid_graph(self):
        self.r['ids'] = [2, 2]
        with self.assertRaises(ValueError):
            single.predict(self.q, lambda _: ([(None, self.q)]*2, self.r), None)

    def test_preserve_original_ids(self):
        def generate(raw):
            image = raw.repeat(16, 0).repeat(16, 1)
            return [('a', image), ('b', image)], self.r

        def choose(obs, anchor, proposals, graph, infer, minimum, *, shadow):
            self.assertFalse(shadow)
            self.assertEqual(graph['edges'].tolist(), [[False, True], [True, False]])
            self.assertAlmostEqual(minimum, .865)
            return [(anchor, obs, dict(source=1))], {}

        scores = [(dict(mean=.95, correlation=.90), None), (dict(mean=.90, correlation=.91), None)]
        with patch.object(single, 'choose', choose), patch.object(single.glare, 'score', side_effect=scores), \
                patch.object(single.glare, 'plausible', side_effect=[False, True]):
            output, log = single.predict(self.q, generate, None)
        self.assertEqual(log['sources'], [2, 0])
        self.assertEqual(log['anchor'], 0)
        self.assertEqual(output[0][2]['source'], 0)

    def test_red_capture_uses_shadow_reference_and_replay(self):
        self.q[:] = (0, 0, 150)

        def generate(raw):
            image = raw.repeat(16, 0).repeat(16, 1)
            return [('a', image), ('b', image)], self.r

        with patch.object(single.glare, 'shadow_render', return_value=self.q) as render, \
                patch.object(single.glare, 'score', return_value=(dict(mean=.92, correlation=.95), None)), \
                patch.object(single.glare, 'plausible', return_value=True), \
                patch.object(single, 'choose', return_value=([], {})) as choose:
            gallery, log = single.predict(self.q, generate, None)
        self.assertEqual(log['guide'], 'matte')
        self.assertEqual(render.call_count, 2)
        self.assertIs(choose.call_args.kwargs['shadow'], True)
        self.assertEqual(gallery, [])
