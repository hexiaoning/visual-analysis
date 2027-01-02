import unittest
import numpy as np
from portrait_field_render_1085 import apply_fields, comparable


class TestFields(unittest.TestCase):
    def test_support(self):
        center = np.full((512, 512, 3), 120, 'uint8')
        valid = np.ones((512, 512), 'f')
        valid[250, 250] = 0
        fields = np.ones((4, 3, 32, 32), 'f')
        pics = apply_fields([center, center], fields, valid)
        self.assertEqual(len(pics), 9)
        self.assertTrue((pics[:, 250, 250] == 120).all())
        self.assertTrue((pics[1:, 255, 255] == 132).all())
        self.assertTrue(comparable(1, 4))
        self.assertFalse(comparable(4, 5))