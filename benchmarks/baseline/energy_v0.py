"""Deterministic energy relaxation of bounded binary hierarchy regions."""
from dataclasses import dataclass
from math import fsum, isfinite
from operator import index

import numpy as np


def _positive(value, name):
    value = index(value)
    if value < 1:
        raise ValueError(f'{name} must be positive')
    return value


def _unit(vectors):
    x = np.asarray(vectors, dtype=np.float64)
    if x.ndim != 2 or not len(x) or not x.shape[1] or not np.all(np.isfinite(x)):
        raise ValueError('expected a nonempty finite vector matrix')
    norms = np.linalg.norm(x, axis=1)
    if np.any(norms <= 0) or not np.all(np.isfinite(norms)):
        raise ValueError('unit affinity requires nonzero finite norms')
    return x / norms[:, None]


def reciprocal(n, l, *, linkage='average', tile=128):
    """RNN waves over indivisible CF rows; return local children, pair count.

    Nonempty normalized-atom CFs, average cosine or Ward. Ties choose the
    lowest node ID; reciprocal pairs are disjoint. No global dense matrix.
    """
    tile = _positive(tile, 'tile')
    raw, l = np.asarray(n), np.asarray(l, dtype=np.float64)
    if (raw.ndim != 1 or raw.dtype.kind not in 'iu' or not len(raw)
            or np.any(raw <= 0) or np.any(raw > 2**50)
            or sum(map(int, raw)) > 2**50 or linkage not in ('average', 'ward')
            or l.ndim != 2 or len(l) != len(raw) or not l.shape[1]
            or not np.all(np.isfinite(l))):
        raise ValueError('invalid linkage or CF inputs')
    n = raw.astype(np.int64, copy=False); k = len(n)
    if np.any(np.linalg.norm(l, axis=1) > n*(1+1e-12)):
        raise ValueError('CF sums must be aggregates of unit vectors')
    counts = np.zeros(2*k-1, dtype=np.int64)
    sums = np.zeros((2*k-1, l.shape[1]))
    counts[:k], sums[:k] = n, l
    active = np.arange(k); children = []; pairs = 0
    while len(active) > 1:
        m = len(active); pairs += m*(m-1)//2
        c = counts[active]; mu = sums[active]/c[:, None]
        norms = np.einsum('ij,ij->i', mu, mu)
        nearest = np.empty(m, dtype=np.int64)
        for start in range(0, m, tile):
            end = min(start+tile, m); dot = mu[start:end] @ mu.T
            if linkage == 'average':
                score = -dot
            else:
                score = np.maximum(0., norms[start:end,None]+norms[None,:]-2*dot)
                score *= c[start:end,None]* (c[None,:]/(c[start:end,None]+c[None,:]))
            # Symmetric mathematical score; deterministic index tie break.
            score[np.arange(end-start), np.arange(start,end)] = np.inf
            nearest[start:end] = np.argmin(score, axis=1)
        left = np.flatnonzero((np.arange(m)<nearest) & (nearest[nearest]==np.arange(m)))
        if not len(left):
            # Floating-point asymmetry across tiles can make a nearest cycle.
            # Refuse instead of silently inventing a merge.
            raise ArithmeticError('no reciprocal pair; numerical tie requires smaller tile')
        right = nearest[left]; merged = np.arange(k+len(children), k+len(children)+len(left))
        a, b = active[left], active[right]
        children.extend(zip(a.tolist(), b.tolist()))
        counts[merged] = counts[a]+counts[b]; sums[merged] = sums[a]+sums[b]
        keep = np.ones(m, dtype=bool); keep[left] = keep[right] = False
        active = np.sort(np.r_[active[keep], merged])
    return np.asarray(children, dtype=np.int64).reshape(-1,2), pairs


@dataclass(frozen=True)
class EnergyPolicy:
    max_frontier: int = 32
    max_regions: int = 32
    max_ascents: int = 1
    change_cost: float = .01
    mass_cost: float = 0.
    expansion_cost: float = .01
    min_gain: float = 1e-8
    linkage: str = 'average'

    def __post_init__(self):
        for name in ('max_frontier', 'max_regions'):
            _positive(getattr(self,name), name)
        if self.max_frontier < 3 or index(self.max_ascents) < 0:
            raise ValueError('frontier must hold at least three units; ascents nonnegative')
        if any(not isfinite(v) or v < 0 for v in (self.change_cost,self.mass_cost,self.expansion_cost,self.min_gain)) or self.linkage not in ('average','ward'):
            raise ValueError('invalid energy policy')


@dataclass(frozen=True)
class _Plan:
    root: int
    rewires: tuple
    exposed: frozenset
    gain: float
    net: float
    frontier: int
    edges: int
    moved_mass: int


@dataclass(frozen=True)
class Relaxation:
    tree: 'EnergyTree'
    regions: int
    tested: int
    pair_comparisons: int
    max_frontier: int
    gain: float
    net_gain: float
    ascents: int
    seeds: int
    rewired_edges: int
    moved_mass: int


class EnergyTree:
    """Binary tree of unit-vector observations; immutable array snapshot.

    Leaves are 0..n-1; row j of children belongs to node n+j. Internal
    IDs need not be topologically ordered. The original tree is untouched.
    """
    def __init__(self, vectors, children):
        self._initialize(_unit(vectors), children)

    def _initialize(self, vectors, children):
        self.vectors = vectors
        self.size = n = len(self.vectors)
        raw = np.asarray(children)
        if raw.shape != (n-1,2) or raw.dtype.kind not in 'iu':
            raise ValueError('expected integer binary children array')
        self.children = ch = np.array(raw,dtype=np.int64,copy=True)
        total = 2*n-1
        if np.any(ch < 0) or np.any(ch >= total) or len(np.unique(ch)) != 2*n-2:
            raise ValueError('invalid children or duplicate owner')
        self.parent = p = np.full(total,-1,dtype=np.int64)
        p[ch.ravel()] = np.repeat(np.arange(n,total),2)
        roots = np.flatnonzero(p==-1)
        if len(roots)!=1:
            raise ValueError('tree must have one root')
        self.root = int(roots[0]); order=[]; stack=[self.root]
        self.entry = np.empty(total,dtype=np.int64)
        while stack:
            node=stack.pop(); self.entry[node]=len(order); order.append(node)
            if node>=n:
                stack.extend(reversed(ch[node-n].tolist()))
        if len(order)!=total:
            raise ValueError('disconnected or cyclic tree')
        self.count = counts = np.ones(total,dtype=np.int64)
        self.sum = sums = np.zeros((total,self.vectors.shape[1]))
        sums[:n] = self.vectors
        self.end = self.entry+1
        self.terms = terms = np.zeros(total)
        for node in reversed(order):
            if node>=n:
                a,b=ch[node-n]; counts[node]=counts[a]+counts[b]; sums[node]=sums[a]+sums[b]
                self.end[node]=max(self.end[a],self.end[b])
                terms[node]=self._term(counts[a],counts[b],sums[a],sums[b])
        self.energy = fsum(terms)
        for a in (self.vectors,ch,p,counts,sums,self.entry,self.end,terms):
            a.setflags(write=False)

    @staticmethod
    def _term(na,nb,la,lb):
        # Shifted cosine affinity is nonnegative, additive over leaf pairs.
        return float((int(na)+int(nb))*.5*(int(na)*int(nb)+float(la@lb)))

    @classmethod
    def build(cls,vectors,*,linkage='average',tile=128):
        x=_unit(vectors); ch,_=reciprocal(np.ones(len(x),dtype=np.int64),x,linkage=linkage,tile=tile)
        result=cls.__new__(cls); result._initialize(x,ch); return result

    def _seeds(self):
        # All legal local binary rotations scored in vectorized bounded pages.
        n=self.size; ch=self.children; roots=np.repeat(np.arange(n,2*n-1),2)
        inner=ch.ravel(); uncle=ch[:,::-1].ravel(); mask=inner>=n
        roots,inner,uncle=roots[mask],inner[mask],uncle[mask]
        out=[]
        for start in range(0,len(roots),1024):
            r,p,c=(x[start:start+1024] for x in (roots,inner,uncle))
            a,b=ch[p-n].T; count=self.count; s=self.sum
            def affinity(i,j):
                return np.einsum('ij,ij->i',s[i],s[j])/(count[i].astype(float)*count[j])
            ab=affinity(a,b); gain=.5*count[a].astype(float)*count[b]*count[c]*(np.maximum(affinity(a,c),affinity(b,c))-ab)
            for j in np.flatnonzero(gain>0):
                out.append((float(gain[j]/float(count[r[j]])),int(r[j]),int(p[j]),float(gain[j])))
        return sorted(out,key=lambda x:(-x[0],x[1],x[2]))

    def _plan(self,root,frontier,exposed,policy,ascents):
        n=self.size; f=np.asarray(sorted(frontier),dtype=np.int64); k=len(f)
        local,pairs=reciprocal(self.count[f],self.sum[f],linkage=policy.linkage)
        # Reuse internal IDs, keeping the scope root stable; match unchanged
        # clades first so mere ID relabeling is not charged as disruption.
        old_clades={}; masks={int(v):1<<i for i,v in enumerate(f)}
        for node in sorted(exposed,key=lambda v:-self.entry[v]):
            a,b=self.children[node-n]; masks[node]=masks[int(a)]|masks[int(b)]
            old_clades[masks[node]]=node
        new_masks=[1<<i for i in range(k)]
        for a,b in local:
            new_masks.append(new_masks[a]|new_masks[b])
        assigned={i:int(v) for i,v in enumerate(f)}
        assigned.update({i:old_clades[m] for i,m in enumerate(new_masks[k:],k) if m in old_clades})
        free=iter(sorted(set(exposed)-set(assigned.values())))
        for i in range(k,2*k-1):
            if i not in assigned:
                assigned[i]=next(free)
        if assigned[2*k-2]!=root:
            raise AssertionError('scope root identity changed')
        counts=list(map(int,self.count[f])); sums=list(self.sum[f]); terms=[]; rewires=[]; edges=mass=0
        for i,(a,b) in enumerate(local,k):
            node=assigned[i]; kids=tuple(sorted((assigned[a],assigned[b])))
            old=tuple(sorted(self.children[node-n].tolist()))
            if kids!=old:
                rewires.append((node,*kids))
                for j,c in zip((a,b),(assigned[a],assigned[b])):
                    if int(self.parent[c])!=node:
                        edges+=1; mass+=counts[j]
            terms.append(self._term(counts[a],counts[b],sums[a],sums[b]))
            counts.append(counts[a]+counts[b]); sums.append(sums[a]+sums[b])
        gain=fsum(self.terms[list(exposed)])-fsum(terms)
        net=(gain-policy.change_cost*edges-policy.mass_cost*mass
             -policy.expansion_cost*(k-3+ascents))
        return _Plan(root,tuple(rewires),frozenset(exposed),gain,net,k,edges,mass),pairs

    def relax(self,policy=EnergyPolicy()):
        """One wave: seed on positive rotation energy; adaptive local rebuilds.

        Scope expansion is heuristic (measured marginal net gain), not a
        proof of global stability. The first stalled cut/ancestor stops.
        Hard limits cap frontier, regions and ascents independently of energy.
        """
        n=self.size; seeds=self._seeds(); chosen=[]; occupied=set(); tested=pairs=maxf=ascents=attempts=0
        for _,root,inner,_ in seeds:
            if attempts>=policy.max_regions:
                break
            if root in occupied or inner in occupied:
                continue
            attempts+=1
            frontier=set(self.children[root-n].tolist()); frontier.remove(inner); frontier.update(self.children[inner-n].tolist())
            exposed={root,inner}; best=None
            for ascent in range(policy.max_ascents+1):
                candidate=None
                # Evaluate nested cuts; expand only while actual net gain improves.
                while True:
                    plan,cost=self._plan(root,frontier,exposed,policy,ascent)
                    tested+=1; pairs+=cost; maxf=max(maxf,plan.frontier)
                    if candidate is not None and plan.net<=candidate.net+policy.min_gain:
                        break
                    candidate=plan
                    if len(frontier)>=policy.max_frontier or plan.net<=policy.min_gain:
                        break
                    branch=max((v for v in frontier if v>=n and v not in occupied),key=lambda v:(self.count[v],-v),default=None)
                    if branch is None:
                        break
                    frontier.remove(branch); frontier.update(self.children[branch-n].tolist()); exposed.add(branch)
                if candidate is None or candidate.net<=policy.min_gain or (best and candidate.net<=best.net+policy.min_gain):
                    break
                best=candidate
                parent=int(self.parent[root])
                if parent<0 or ascent==policy.max_ascents or parent in occupied or len(frontier)>=policy.max_frontier:
                    break
                # Ascend the last evaluated cut. No remote subtree contents needed.
                sibling=next(v for v in self.children[parent-n].tolist() if v!=root)
                frontier.add(sibling); exposed.add(parent); root=parent; ascents+=1
            if best and best.rewires and not (best.exposed & occupied):
                chosen.append(best); occupied.update(best.exposed)
        if not chosen:
            return Relaxation(self,0,tested,pairs,maxf,0.,0.,ascents,len(seeds),0,0)
        ch=self.children.copy()
        for plan in chosen:
            for node,a,b in plan.rewires:
                ch[node-n]=a,b
        result=EnergyTree.__new__(EnergyTree); result._initialize(self.vectors,ch)
        gain=fsum(self.terms-result.terms); expected=fsum(p.gain for p in chosen)
        net=gain-fsum(p.gain-p.net for p in chosen)
        rounding=max(1e-7,32*np.spacing(max(self.energy,result.energy)))
        if gain<=0 or net<=0 or result.energy>self.energy or not np.isclose(gain,expected,rtol=1e-8,atol=rounding):
            raise ArithmeticError('wave energy verification failed')
        return Relaxation(result,len(chosen),tested,pairs,maxf,gain,net,ascents,len(seeds),
                          sum(p.edges for p in chosen),sum(p.moved_mass for p in chosen))
