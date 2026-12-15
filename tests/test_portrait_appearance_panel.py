import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import portrait_appearance_panel as panel


class PanelTests(unittest.TestCase):
    def test_all_references_get_same_frozen_set(self):
        images = [np.full((512, 512, 3), c*32, np.uint8) for c in range(5)]
        records = [('one', images[:2], images[2:])]
        data = panel.prepare(records, 5)
        self.assertEqual(len(data['items']), 2)
        one, two = data['items']
        self.assertNotEqual(one['reference'], two['reference'])
        self.assertEqual(set(one['choices']), set(two['choices']))
        self.assertEqual(len(one['choices']), 3)
        self.assertEqual(set(one), {'input', 'reference', 'choices'})
        self.assertEqual(len(data['photos']), 5)
        self.assertEqual(panel.prepare(records, 5), data)

    def test_offline_html_and_escape(self):
        pic = np.zeros((512, 512, 3), np.uint8)
        with TemporaryDirectory() as root:
            page = Path(root)/'inspect.html'
            panel.write([('</script>', [pic], [pic])], page, seed=22)
            html = page.read_text(encoding='utf8')
            self.assertEqual(html.count('</script>'), 1)
            data = json.loads(html.split('const data=')[1].split(';\nconst get=')[0])
            self.assertEqual(data['items'][0]['input'], '</script>')
            self.assertIn("default-src 'none'", html)
            self.assertNotIn('/*PAYLOAD*/', html)

    def test_duplicate_images_missing_choices_and_bad_input(self):
        pic = np.zeros((512, 512, 3), np.uint8)
        rows = [('a', [pic], [pic])]
        for group in ([], rows*2, [('a', [pic], [pic, pic])], [('a', [pic], [])],
                      [('a', [pic[:32]], [pic])]):
            with self.assertRaises(ValueError):
                panel.prepare(group, 2)
