"""Tests for common quality metric and reproducible benchmark inputs."""
import unittest
import numpy as np
from bench_repair import dataset, purity, run


class BenchmarkTests(unittest.TestCase):
    def test_purity_binary_and_multifurcating(self):
        y = [0, 0, 1, 1]
        self.assertEqual(purity({4:[0,1],5:[2,3],6:[4,5]},6,y),1.)
        self.assertEqual(purity({4:[0,2],5:[1,3],6:[4,5]},6,y),.5)
        self.assertEqual(purity({4:[0,1,2,3]},4,y),.5)
        self.assertEqual(purity({4:[0,1,2],5:[4,3]},5,y),(2/3+.5)/2)

    def test_purity_validates_tree(self):
        with self.assertRaises(ValueError):
            purity({4:[0,1,1,3]},4,[0,0,1,1])
        with self.assertRaises(ValueError):
            purity({4:[0,1,2]},4,[0,0,1,1])
        with self.assertRaises(ValueError):
            purity({4:[0,1]},4,[0,1])

    def test_seeded_inputs(self):
        a,y=dataset('separated',42,32)
        b,z=dataset('separated',42,32)
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(y,z)
        np.testing.assert_allclose(np.linalg.norm(a,axis=1),1.)

    def test_invalid_options(self):
        with self.assertRaises(ValueError):
            run(['separated'],[0],32,2,1,1)
        with self.assertRaises(ValueError):
            run(['separated'],[0],32,16,0,1)


if __name__=='__main__':
    unittest.main()
