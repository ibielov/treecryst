import unittest
import numpy as np
from treecryst import CFTable, Hierarchy, Move, Projection, score_projections


def fixture():
    # 0=root, 1/2=leaf groups, 3..6=atomic items. Groups start mixed.
    return Hierarchy.from_vectors([-1, 0, 0, 1, 1, 2, 2],
                                  [True]*3+[False]*4,
                                  [[1., 0.], [-1., 0.], [-1., 0.], [1., 0.]])


class GrinchTests(unittest.TestCase):
    def test_exchange_and_graft(self):
        h = fixture()
        moves = [Move('graft', ((4, 2),)), Move('exchange', ((4, 2), (6, 1)))]
        plans = [h.plan(m) for m in moves]
        ref = score_projections(h.cf, plans, method='scalar')
        self.assertAlmostEqual(ref[1].gain, 4.)
        for method in ('direct', 'gram'):
            self.assertEqual(score_projections(h.cf, plans, method=method), ref)
            got = score_projections(h.cf, plans, method=method, verify=False)
            np.testing.assert_allclose([s.gain for s in got], [s.gain for s in ref], atol=1e-12)
        result = h.search(moves, method='gram')
        self.assertTrue(result.complete and result.exact)
        self.assertEqual(result.best, moves[1])
        new = h.apply(result.best)
        np.testing.assert_array_equal(h.cf.l[0], new.cf.l[0])
        self.assertEqual(h.parent[4], 1)
        self.assertEqual(new.parent[4], 2)
        self.assertEqual(new.parent[6], 1)

    def test_rotation(self):
        h = Hierarchy.from_vectors([-1, 0, 0, 1, 1, 2, 3, 4, 5],
                                   [True]*6+[False]*3, [[1.,0.],[-1.,0.],[-1.,0.]])
        # 2 is an internal group, 3 a leaf group. 1 can own both group types.
        move = Move('rotation', ((3, 0), (2, 1)))
        plan = h.plan(move)
        self.assertIsNotNone(plan)
        ref = score_projections(h.cf, [plan], method='scalar')[0]
        for method in ('direct', 'gram'):
            got = score_projections(h.cf, [plan], method=method, verify=False)[0]
            self.assertAlmostEqual(got.gain, ref.gain)
        self.assertAlmostEqual(ref.gain, 2.)
        self.assertEqual(h.apply(move).parent[2], 1)

    def test_randomized_scores_and_full_recompute(self):
        rng = np.random.default_rng(42)
        for _ in range(8):
            h = Hierarchy.from_vectors([-1,0,0,0]+[1]*5+[2]*5+[3]*5,
                [True]*4+[False]*15, rng.normal(size=(15, 23))/8)
            moves = [m for m in h.candidates() if h.plan(m) is not None]
            plans = [h.plan(m) for m in moves]
            ref = score_projections(h.cf, plans, method='scalar')
            for method in ('direct', 'gram'):
                got = score_projections(h.cf, plans, method=method, verify=False, batch_size=13)
                np.testing.assert_allclose([s.gain for s in got], [s.gain for s in ref], atol=1e-10)
                self.assertEqual([s.eligible for s in got], [s.eligible for s in ref])
            for move, score in zip(moves, ref):
                if score.eligible and score.gain > 1e-8:
                    new = h.apply(move)
                    def cost(t):
                        return sum(t.cf.q[i] - t.cf.l[i]@t.cf.l[i]/t.cf.n[i]
                                   for i in range(len(t.parent)) if t.groups[i] and t.cf.n[i])
                    self.assertAlmostEqual(cost(h)-cost(new), score.gain, places=10)

    def test_bounds_and_bad_inputs(self):
        h = fixture()
        self.assertIsNone(h.plan(Move('graft', ((3, 0),))))
        self.assertIsNone(h.plan(Move('graft', ((1, 1),))))
        self.assertIsNone(h.plan(Move('exchange', ((3, 2), (4, 2)))))
        self.assertFalse(h.search(max_evaluations=1).complete)
        with self.assertRaises(ValueError):
            score_projections(h.cf, [h.plan(Move('graft', ((3, 2),)))], max_bytes=8)
        with self.assertRaises(ValueError):
            CFTable([1], [[np.nan]], [1.])
        with self.assertRaises(ValueError):
            Hierarchy.from_vectors([1, 0], [True, True], np.empty((0, 2)))

    def test_empty_and_zero_resultant(self):
        h = Hierarchy.from_vectors([-1, -1, 0, 1, 1], [True,True,False,False,False],
                                   [[1.,0.], [1.,0.],[-1.,0.]])
        p = h.plan(Move('graft', ((2, 1),)))
        ref = score_projections(h.cf, [p], method='scalar')
        for method in ('direct', 'gram'):
            self.assertEqual(score_projections(h.cf, [p], method=method, verify=False), ref)

    def test_aggregate_cross_terms_and_invalid_projection(self):
        # Source and destination contain unequal sized raw CFs. Exchange
        # both subtrees, retaining the shared ancestor's cancelling effects.
        cf = CFTable([7, 6, 13, 2, 4], [[3., 1.], [-1., 2.], [2., 3.],
                     [1., .5], [-2., 0.]], [8., 9., 17., 2., 5.])
        plan = Projection(((0,3,-1), (2,3,-1), (1,3,1), (2,3,1),
                           (1,4,-1), (2,4,-1), (0,4,1), (2,4,1)))
        ref = score_projections(cf, [plan], method='scalar')[0]
        for method in ('direct', 'gram'):
            self.assertAlmostEqual(score_projections(cf, [plan], method=method,
                verify=False)[0].gain, ref.gain)
        with self.assertRaises(ValueError):
            score_projections(cf, [Projection(((0,99,1),))])
        with self.assertRaises(ValueError):
            score_projections(cf, [Projection(((1,4,-1), (1,4,-1)))])

    def test_search_exact_and_fast_and_duplicate_budget(self):
        h = fixture()
        moves = list(h.candidates())
        for method in ('direct', 'gram'):
            reference = h.search(moves, method='scalar')
            fast = h.search(moves, method=method, verify=False, batch_size=2)
            self.assertFalse(fast.exact)
            self.assertEqual((fast.best, fast.score), (reference.best, reference.score))
            self.assertEqual(h.search(moves, method=method, batch_size=2), reference)
        move = Move('exchange', ((4, 2), (6, 1)))
        self.assertTrue(h.search([move, move], max_evaluations=1).complete)
        self.assertEqual(h.search([move, move], max_evaluations=1).evaluated, 1)
        self.assertIsNone(h.search([move], required_gain=4.).best)

    def test_structural_constraints(self):
        h = fixture()
        locked = Hierarchy(h.parent, h.groups, h.cf, immutable=[4])
        move = Move('exchange', ((4, 2), (6, 1)))
        self.assertIsNone(locked.plan(move))
        limited = Hierarchy(h.parent, h.groups, h.cf, max_children=2)
        self.assertIsNone(limited.plan(Move('graft', ((4, 2),))))
        with self.assertRaises(ValueError):
            Hierarchy(h.parent, h.groups, h.cf, max_depth=1)
        with self.assertRaises(ValueError):
            Hierarchy.from_vectors([-1, 0, 0, 1], [True, True, False, False],
                                   [[1., 0.], [0., 1.]])
        with self.assertRaises(ValueError):
            h.apply(Move('graft', ((1, 1),)))

    def test_leaf_gate_and_determinism(self):
        h = fixture()
        moves = [Move('exchange', ((3, 2), (5, 1))), Move('exchange', ((4, 2), (6, 1)))]
        self.assertEqual(h.search(moves).best, h.search(reversed(moves)).best)
        h = Hierarchy.from_vectors([-1,-1,0,0,1,1], [True,True,False,False,False,False],
                                   [[1.,0.],[1.,0.],[-1.,0.],[-1.,0.]])
        p = h.plan(Move('graft', ((2, 1),)))
        self.assertFalse(score_projections(h.cf, [p], max_leaf_dispersion=.01)[0].eligible)


if __name__ == '__main__':
    unittest.main()
