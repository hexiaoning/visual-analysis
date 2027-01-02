import unittest
import numpy as np

from portrait_edge_support_1134 import representative, supported, chromatic_views, moderated


def row(clarity, match=.95):
    return dict(clear=True, detector=.8, eye=.9, train=.9, periodicity=.02,
                match=match, feature=.8, clarity=clarity, inner=[.9]*4,
                raw_eye=.9, raw_other=.9)


class EdgeSupport(unittest.TestCase):
    def test_tie(self):
        report = dict(meta=dict(size=80), rows=[row(3.), row(4., .94)], links=[])
        self.assertEqual(representative(report), [1])
        report['rows'][1]['match'] = .90
        self.assertEqual(representative(report), [0])

    def test_keep_diversity(self):
        report = dict(meta=dict(size=80), rows=[row(3.), row(4.)], links=[(0, 1)])
        self.assertEqual(representative(report), [0, 1])

    def test_never_admit_rejected(self):
        report = dict(meta=dict(size=80), rows=[row(3.), row(6.)], links=[])
        report['rows'][1]['clear'] = False
        self.assertEqual(representative(report), [0])
        report['rows'][0]['feature'] = np.nan
        self.assertEqual(representative(report), [])

    def test_no_lattice(self):
        raw = np.full((512, 512, 3), 118, 'uint8')
        z, meta = supported(raw, raw, ())
        self.assertIsNone(meta['size'])
        np.testing.assert_array_equal(z, raw[None])

    def test_channel_routing(self):
        raw = np.full((512, 512, 3), 40, 'uint8')
        self.assertEqual(chromatic_views(raw), [])
        raw[..., 2] = 95
        for fn in (chromatic_views, moderated):
            views = fn(raw)
            self.assertEqual(len(views), 4)
            for x in views:
                self.assertEqual(x.shape, raw.shape)
                self.assertEqual(x.dtype, raw.dtype)