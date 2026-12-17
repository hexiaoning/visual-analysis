import unittest
from unittest.mock import patch

import numpy as np

import portrait_appearance_screen as app


class ScreenAppearanceTests(unittest.TestCase):
    def setUp(self):
        self.pic = np.full((512, 512, 3), 124, np.uint8)
        self.proxy = self.pic[:32, :32]
        self.good = dict(mean=.9, min=.7, pre_detail=2., detail=2., correlation=.9)

    def test_bad_replay_and_error_rejected(self):
        with patch.object(app.style, 'screen_input', return_value=self.proxy):
            for pic, e in [(self.pic+2, 0.), (self.pic, -1.), (self.pic, np.nan)]:
                with self.assertRaises(ValueError):
                    app.select(self.pic, [pic], [e], object())

    def test_does_not_force_the_center_and_filters_before_selection(self):
        with (patch.object(app.style, 'screen_input', return_value=self.proxy),
              patch.object(app.shared, '_guidance', return_value=(self.pic, None)),
              patch.object(app.light, 'register', return_value=self.pic),
              patch.object(app.light, 'present', return_value=self.pic),
              patch.object(app.shared, 'measure', side_effect=[
                  self.good, dict(self.good, mean=.8), self.good, dict(self.good, correlation=.81)]),
              patch.object(app.atlas, 'select', return_value=[]) as select):
            app.select(self.pic, [self.pic]*5, [1., 1., 1., 1., 1.5], object())
            photos, fixed, options = select.call_args.args[:3]
            self.assertEqual(fixed, ())
            self.assertEqual(list(photos), [0, 2])
            self.assertEqual(list(options), [0, 2])

    def test_rejects_unsupported_center(self):
        with (patch.object(app.style, 'screen_input', return_value=self.proxy),
              patch.object(app.shared, '_guidance', return_value=(self.pic, None)),
              patch.object(app.light, 'register', return_value=self.pic),
              patch.object(app.light, 'present', return_value=self.pic),
              patch.object(app.shared, 'measure', return_value=dict(self.good, detail=0.))):
            self.assertEqual(app.select(self.pic, [self.pic], [0.], object()), [])

    def test_device_fallback_and_direct_prediction(self):
        with (patch.object(app.style, 'screen_input', return_value=self.proxy),
              patch.object(app.style, 'split_runner',
                           side_effect=[RuntimeError(), (None, None, ['CPU'])]) as split,
              patch.object(app.generator, '_prepare', return_value=(None, self.pic)),
              patch.object(app.controls, 'render', return_value=[]),
              patch.object(app, 'select', return_value=[])):
            self.assertEqual(app.predict(self.pic, None, None, None, None), ([], ['CPU']))
            self.assertEqual([c.args[1] for c in split.call_args_list], ['GPU', 'CPU'])
