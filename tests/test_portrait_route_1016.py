import unittest
from portrait_route_1016 import rerank


class Selection(unittest.TestCase):
    def setUp(self):
        self.s = dict(ids=[0], distinct=False, floor=2., edge=[2.5, 1.8],
                      eligible=[True, False], detect=[.7, .6],
                      replay=[dict(eye=.8, train=.8), dict(eye=.85, train=.9)])

    def test_switch(self):
        result = rerank(self.s, [3, 2])
        self.assertEqual(result['ids'], [1])
        self.assertEqual(result['original_eligible'], [True, False])
        self.assertEqual(self.s['ids'], [0])

    def test_guard(self):
        for overrides in (dict(edge=[2.5, 1.5]), dict(floor=0),
                          dict(edge=[2.5, float('nan')]), dict(distinct=True),
                          dict(ids=[]), dict(ids=[0, 1]), dict(detect=[.9, .3]),
                          dict(replay=self.s['replay'][::-1]),
                          dict(replay=[dict(eye=.6, train=.6), dict(eye=.54, train=1.)])):
            item = dict(self.s, **overrides)
            self.assertIs(rerank(item, [2, 3]), item)
        self.assertIs(rerank(self.s, [1, 3]), self.s)