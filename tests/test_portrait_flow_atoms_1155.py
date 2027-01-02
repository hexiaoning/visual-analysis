import unittest
import numpy as np
from portrait_flow_atoms_1155 import blocks,train,encode,decode,cues,propose,N,D
from portrait_preimage import BlockMeanCamera


class FlowAtoms(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)
        self.field = self.rng.standard_normal((288,320,3)).astype('f')
        self.book = train([self.field],stages=2,size=4)

    def test_quantization(self):
        x = blocks(self.field)
        c = encode(x,self.book)
        self.assertEqual(c.shape,(2,N))
        residual = x
        for centers,idx in zip(self.book,c):
            np.testing.assert_array_equal(centers[0],0)
            err = residual-centers[idx]
            self.assertLessEqual((err**2).sum(),(residual**2).sum())
            residual = err
        np.testing.assert_array_equal(decode(c,self.book),decode(c.copy(),self.book))

    def test_coordinates(self):
        field = np.zeros_like(self.field)
        field[32:48,48:64,0]=2
        x = blocks(field)
        idx = 2*20+3
        book = np.stack([np.zeros(D),x[idx]])[None].astype('f')
        result = decode(encode(x,book),book)
        self.assertEqual(result[20,28,0],4)
        self.assertEqual(result[28,20,0],0)

    def test_invalid(self):
        with self.assertRaises(ValueError):
            decode(np.full((1,N),4,'uint8'),self.book)
        with self.assertRaises(ValueError):
            blocks(self.field[:32])
        with self.assertRaises(ValueError):
            train([self.field],size=257)
        with self.assertRaises(ValueError):
            encode(blocks(self.field),np.zeros((1,257,D)))

    def test_blind_replay(self):
        p = self.rng.integers(0,256,(512,512,3),dtype=np.uint8)
        cam = BlockMeanCamera(16)
        obs = cam.forward(p)
        x = cues(obs,p)
        lib = encode(blocks(self.field),self.book).T
        bank = list(propose(obs,p,self.book,x,lib))
        self.assertEqual(len(bank),5)
        self.assertTrue(all(cam.contains(obs,v) for v in bank))