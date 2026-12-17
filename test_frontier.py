import unittest
from itertools import combinations
import numpy as np
from treecryst.frontier import CutPolicy, Unit, evaluate_cut, recombine


def atom(key, x):
    return Unit(key,1,tuple(x),1.)


class FrontierTests(unittest.TestCase):
    def setUp(self):
        self.groups={'g1':[atom('a',(1.,0.)),atom('b',(0.,1.))],
                     'g2':[atom('c',(1.,0.)),atom('d',(0.,1.))]}
        self.policy=CutPolicy(max_children=2,change_cost=0.,expansion_cost=0.)

    def test_recombination(self):
        p=recombine(self.groups,parent_mass=4,policy=self.policy)
        self.assertTrue(p.accepted)
        self.assertEqual(p.gain,2.)
        self.assertEqual(len(p.assignments),2)
        self.assertEqual({frozenset(ids) for _,ids in p.memberships},{frozenset(('a','c')),frozenset(('b','d'))})
        self.assertEqual(p,evaluate_cut(self.groups,dict(p.memberships),parent_mass=4,policy=self.policy))

    def test_full_parent_mass_and_disruption(self):
        p=recombine(self.groups,parent_mass=10,policy=self.policy)
        self.assertEqual(p.gain,8.)
        p=recombine(self.groups,parent_mass=10,policy=CutPolicy(max_children=2,change_cost=5.))
        self.assertFalse(p.accepted)

    def test_nonbinary_opaque_cf_exact_pairwise(self):
        rng=np.random.default_rng(5); x=rng.normal(size=(18,5)); x/=np.linalg.norm(x,axis=1)[:,None]
        units=[Unit(str(i),3,tuple(x[3*i:3*i+3].sum(axis=0)),3.,'group') for i in range(6)]
        groups={'x':units[:3],'y':units[3:]}
        membership={'x':('0','2','4'),'y':('1','3','5')}
        p=evaluate_cut(groups,membership,parent_mass=24,policy=CutPolicy())
        def cost(m):
            owners={int(u):g for g,ids in m.items() for u in ids}
            counts={g:3*len(ids) for g,ids in m.items()}
            return sum((1+x[i]@x[j])*.5*(counts[owners[i//3]] if owners[i//3]==owners[j//3] else 24)
                       for i,j in combinations(range(len(x)),2) if i//3!=j//3)
        old={g:[u.key for u in us] for g,us in groups.items()}
        self.assertAlmostEqual(p.gain,cost(old)-cost(membership),places=10)

    def test_invalid_cuts(self):
        with self.assertRaises(ValueError):
            evaluate_cut(self.groups,{'g1':['a','b'],'g2':['a','d']},parent_mass=4)
        with self.assertRaises(ValueError):
            recombine(self.groups,parent_mass=3)
        with self.assertRaises(ValueError):
            recombine(self.groups,parent_mass=4,policy=CutPolicy(max_frontier=3))

    def test_budget_and_stability(self):
        class Stop(Exception): pass
        def stop(): raise Stop()
        with self.assertRaises(Stop):
            recombine(self.groups,parent_mass=4,check_budget=stop)
        p=recombine(self.groups,parent_mass=4,policy=self.policy)
        byid={u.key:u for us in self.groups.values() for u in us}
        new={g:[byid[u] for u in ids] for g,ids in p.memberships}
        self.assertFalse(recombine(new,parent_mass=4,policy=self.policy).accepted)


if __name__=='__main__': unittest.main()
