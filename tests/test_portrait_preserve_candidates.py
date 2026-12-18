import unittest
import numpy as np
from portrait_preserve_candidates import expand


class PreserveTest(unittest.TestCase):
    def test_random_graphs(self):
        rng = np.random.default_rng(705)
        for n in range(1, 6):
            for _ in range(25):
                old = rng.choice(9, n, replace=False).tolist()
                m = np.triu(rng.random((13, 13)) > .25, 1)
                edges = m | m.T
                edges[np.ix_(old, old)] = True
                np.fill_diagonal(edges, False)
                ok = rng.random(13) > .2
                ok[old] = True
                rec = dict(old=old, edges=edges.tolist(), distances=(1.-np.eye(13)).tolist(),
                           diagnostics=[dict(eligible=bool(t)) for t in ok])
                ids = expand(rec)
                self.assertEqual(ids[:n], old)
                self.assertLessEqual(len(ids), 5)
                self.assertTrue(all(i >= 9 for i in ids[n:]))
                self.assertTrue(ok[ids].all())
                self.assertTrue(all(edges[i, j] for i in ids for j in ids if i != j))
                if len(ids) < 5:
                    self.assertFalse(any(ok[j] and edges[j, ids].all() for j in range(9, 13)))
                rec['old'] = [0, 0]
                with self.assertRaises(ValueError):
                    expand(rec)
