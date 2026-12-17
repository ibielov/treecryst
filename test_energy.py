import unittest
import numpy as np
from treecryst.energy import EnergyTree, EnergyPolicy, reciprocal

class EnergyTests(unittest.TestCase):
    def test_rotation(self):
        # A and C similar; A and B are initially siblings.
        t=EnergyTree([[1.,0.],[-1.,0.],[1.,0.]],[[0,1],[3,2]])
        r=t.relax(EnergyPolicy(max_frontier=3,max_ascents=0,change_cost=0.))
        self.assertEqual(r.regions,1)
        self.assertAlmostEqual(r.gain,1.)
        np.testing.assert_array_equal(t.children,[[0,1],[3,2]])
        self.assertEqual(set(r.tree.children[0]),{0,2})
        self.assertEqual(r.tree.relax().regions,0)
    def test_penalty(self):
        t=EnergyTree([[1.,0.],[-1.,0.],[1.,0.]],[[0,1],[3,2]])
        self.assertEqual(t.relax(EnergyPolicy(change_cost=10)).regions,0)
        self.assertEqual(t.relax(EnergyPolicy(mass_cost=10)).regions,0)
        r=t.relax(EnergyPolicy(change_cost=.1))
        self.assertGreater(r.rewired_edges,0)
        self.assertAlmostEqual(r.net_gain,r.gain-.1*r.rewired_edges)
    def test_disjoint_regions(self):
        t=EnergyTree([[1.,0.],[-1.,0.],[1.,0.],[0.,1.],[0.,-1.],[0.,1.]],[[0,1],[6,2],[3,4],[8,5],[7,9]])
        r=t.relax(EnergyPolicy(max_frontier=3,max_ascents=0,max_regions=8,change_cost=0.))
        self.assertEqual(r.regions,2)
        self.assertAlmostEqual(r.gain,2.)
        np.testing.assert_array_equal(t.children[-1],r.tree.children[-1])
    def test_exact_energy(self):
        rng=np.random.default_rng(2)
        t=EnergyTree.build(rng.normal(size=(48,11)))
        def brute(t):
            result=0.
            for i in range(t.size):
                path=set(); p=i
                while p>=0: path.add(p); p=int(t.parent[p])
                for j in range(i+1,t.size):
                    p=j
                    while p not in path: p=int(t.parent[p])
                    result+=t.count[p]*(1+t.vectors[i]@t.vectors[j])/2
            return result
        self.assertAlmostEqual(t.energy,brute(t),places=8)
        ch=t.children.copy(); perm=rng.permutation(t.size); mask=ch<t.size; ch[mask]=perm[ch[mask]]
        t=EnergyTree(t.vectors,ch)
        for _ in range(4):
            r=t.relax(EnergyPolicy(max_frontier=12,max_regions=10,max_ascents=2))
            self.assertLessEqual(r.max_frontier,12); self.assertGreaterEqual(r.gain,0.)
            self.assertAlmostEqual(r.tree.energy,brute(r.tree),places=8)
            t=r.tree
    def test_incremental_matches_full_rebuild_and_seed_scan(self):
        for seed in range(4):
            rng=np.random.default_rng(seed)
            x=rng.normal(size=(128,32))
            base=EnergyTree.build(x)
            ch=base.children.copy(); perm=rng.permutation(base.size)
            mask=ch<base.size; ch[mask]=perm[ch[mask]]
            t=EnergyTree(x,ch)
            policy=EnergyPolicy(max_frontier=16,max_regions=8,max_ascents=2)
            for _ in range(8):
                r=t.relax(policy); new=r.tree
                full=EnergyTree(x,new.children)
                np.testing.assert_array_equal(new.parent,full.parent)
                np.testing.assert_array_equal(new.count,full.count)
                np.testing.assert_array_equal(new.entry,full.entry)
                np.testing.assert_array_equal(new.end,full.end)
                np.testing.assert_allclose(new.sum,full.sum,rtol=1e-11,atol=1e-11)
                np.testing.assert_allclose(new.terms,full.terms,rtol=1e-11,atol=1e-11)
                self.assertAlmostEqual(new.energy,full.energy,places=8)
                new._seed_index()
                complete,_=new._score_seeds(range(new.size,len(new.parent)))
                self.assertEqual(set(new._seed_scores),{z[1:3] for z in complete})
                for z in complete:
                    np.testing.assert_allclose(new._seed_scores[z[1:3]],z,rtol=1e-12,atol=1e-12)
                if not r.regions: break
                t=new

    def test_dirty_pages_and_snapshot_branching(self):
        rng=np.random.default_rng(7)
        x=rng.normal(size=(1024,16)); active=np.arange(len(x)); ch=[]
        while len(active)>1:
            m=len(active)//2
            ch.extend(zip(active[:2*m:2],active[1:2*m:2]))
            active=np.r_[active[2*m:],np.arange(len(x)+len(ch)-m,len(x)+len(ch))]
        t=EnergyTree(x,ch); policy=EnergyPolicy(max_frontier=8,max_regions=2,max_ascents=1)
        old_children=t.children.copy(); old_sum=t.sum.copy()
        first=t.relax(policy); repeated=t.relax(policy)
        self.assertGreater(first.regions,0)
        self.assertEqual(repeated.seed_rows_scored,0)
        self.assertEqual(first.gain,repeated.gain)
        np.testing.assert_array_equal(first.tree.children,repeated.tree.children)
        self.assertTrue(any(a is b for a,b in zip(t._sums.pages,first.tree._sums.pages)))
        self.assertLess(first.copied_sum_rows,len(t.parent))
        self.assertLess(first.updated_rows,len(t.children))
        self.assertIsNone(first.tree._sum_array)
        self.assertIsNone(first.tree._traversal)
        second=first.tree.relax(policy)
        self.assertLess(second.seed_rows_scored,first.seed_rows_scored)
        np.testing.assert_array_equal(t.children,old_children)
        np.testing.assert_array_equal(t.sum,old_sum)
        self.assertFalse(first.tree.sum.flags.writeable)

    def test_stable_snapshot_does_not_rescore(self):
        t=EnergyTree.build(np.eye(64))
        first=t.relax(); second=t.relax()
        self.assertEqual(first.regions,0)
        self.assertGreater(first.seed_rows_scored,0)
        self.assertEqual(second.seed_rows_scored,0)
        self.assertIs(first.tree,t)
        self.assertIs(second.tree,t)

    def test_linkages_and_ties(self):
        for method in ('average','ward'):
            x=np.eye(12)
            t=EnergyTree.build(x,linkage=method,tile=3)
            self.assertEqual(t.count[t.root],12)
            self.assertEqual(t.relax().regions,0)
            self.assertEqual(EnergyTree.build([[1.]],linkage=method).size,1)
    def test_invalid(self):
        with self.assertRaises(ValueError): EnergyTree([[1.],[1.]],[[0,0]])
        with self.assertRaises(ValueError): EnergyTree.build([[0.]])
        with self.assertRaises(ValueError): EnergyPolicy(max_frontier=2)
        with self.assertRaises(ValueError): reciprocal([1.5],[[1.]])
        with self.assertRaises(ValueError): reciprocal([1],[[2.]])
        with self.assertRaises(ValueError): reciprocal([1],[[np.nan]])
if __name__=='__main__': unittest.main()
