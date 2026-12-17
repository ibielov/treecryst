"""Deterministic energy relaxation of bounded binary hierarchy regions."""
from dataclasses import dataclass
from heapq import heapify, heappop, heappush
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
    seed_rows_scored: int = 0
    updated_rows: int = 0
    copied_sum_rows: int = 0


class _SumPages:
    """Persistent CF vector rows; immutable fixed-size pages, local copy-on-write."""
    page_size = 128

    def __init__(self, sums):
        self.pages = tuple(sums[i:i+self.page_size] for i in range(0,len(sums),self.page_size))
        self.shape = sums.shape
        for page in self.pages:
            page.setflags(write=False)

    def __getitem__(self, key):
        if isinstance(key, (int,np.integer)):
            page, row = divmod(int(key), self.page_size)
            return self.pages[page][row]
        ids = np.asarray(key,dtype=np.int64)
        flat = ids.ravel()
        out = np.empty((len(flat),self.shape[1]))
        if len(flat):
            pages = flat//self.page_size
            for page in np.unique(pages):
                at = np.flatnonzero(pages==page)
                out[at] = self.pages[page][flat[at]%self.page_size]
        return out.reshape(ids.shape+(self.shape[1],))

    def replace(self, rows):
        pages = list(self.pages); changed = {}
        for node, value in rows.items():
            page, row = divmod(node,self.page_size)
            if page not in changed:
                changed[page] = pages[page].copy()
            changed[page][row] = value
        for page, value in changed.items():
            value.setflags(write=False); pages[page] = value
        result = type(self).__new__(type(self))
        result.pages, result.shape = tuple(pages), self.shape
        return result, sum(len(v) for v in changed.values())

    def array(self):
        out = np.concatenate(self.pages,axis=0)
        out.setflags(write=False)
        return out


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
        entry = np.empty(total,dtype=np.int64)
        while stack:
            node=stack.pop(); entry[node]=len(order); order.append(node)
            if node>=n:
                stack.extend(reversed(ch[node-n].tolist()))
        if len(order)!=total:
            raise ValueError('disconnected or cyclic tree')
        self.count = counts = np.ones(total,dtype=np.int64)
        sums = np.zeros((total,self.vectors.shape[1]))
        sums[:n] = self.vectors
        end = entry+1
        self.terms = terms = np.zeros(total)
        for node in reversed(order):
            if node>=n:
                a,b=ch[node-n]; counts[node]=counts[a]+counts[b]; sums[node]=sums[a]+sums[b]
                end[node]=max(end[a],end[b])
                terms[node]=self._term(counts[a],counts[b],sums[a],sums[b])
        self.energy = fsum(terms)
        for a in (self.vectors,ch,p,counts,sums,entry,end,terms):
            a.setflags(write=False)
        self._sums = _SumPages(sums)
        self._traversal = entry,end
        self._sum_array = sums
        self._seed_scores = None
        self._seed_heap = ()
        self._dirty = None  # initial snapshot: one full seed-index build

    @property
    def sum(self):
        """Read-only dense view; only materialized on explicit public access."""
        if self._sum_array is None:
            self._sum_array = self._sums.array()
        return self._sum_array

    def _traversal_arrays(self):
        if self._traversal is None:
            entry = np.empty(len(self.parent),dtype=np.int64)
            order=[]; stack=[self.root]
            while stack:
                node=stack.pop(); entry[node]=len(order); order.append(node)
                if node>=self.size:
                    stack.extend(reversed(self.children[node-self.size].tolist()))
            end=entry+1
            for node in reversed(order):
                if node>=self.size:
                    a,b=self.children[node-self.size]; end[node]=max(end[a],end[b])
            entry.setflags(write=False); end.setflags(write=False)
            self._traversal=entry,end
        return self._traversal

    @property
    def entry(self):
        return self._traversal_arrays()[0]

    @property
    def end(self):
        return self._traversal_arrays()[1]

    @staticmethod
    def _term(na,nb,la,lb):
        # Shifted cosine affinity is nonnegative, additive over leaf pairs.
        return float((int(na)+int(nb))*.5*(int(na)*int(nb)+float(la@lb)))

    @classmethod
    def build(cls,vectors,*,linkage='average',tile=128):
        x=_unit(vectors); ch,_=reciprocal(np.ones(len(x),dtype=np.int64),x,linkage=linkage,tile=tile)
        result=cls.__new__(cls); result._initialize(x,ch); return result

    def _score_seeds(self, roots):
        # Each seed depends on a root's two children, an internal child's
        # two children, and their CFs. Rescore only dirty root IDs.
        n=self.size; ch=self.children
        roots=np.repeat(np.asarray(roots,dtype=np.int64),2)
        inner=ch[roots[::2]-n].ravel()
        uncle=ch[roots[::2]-n,::-1].ravel(); mask=inner>=n
        roots,inner,uncle=roots[mask],inner[mask],uncle[mask]
        out=[]
        for start in range(0,len(roots),1024):
            r,p,c=(x[start:start+1024] for x in (roots,inner,uncle))
            a,b=ch[p-n].T; count=self.count
            s=self._sum_array if self._sum_array is not None else self._sums
            def affinity(i,j):
                return np.einsum('ij,ij->i',s[i],s[j])/(count[i].astype(float)*count[j])
            ab=affinity(a,b); gain=.5*count[a].astype(float)*count[b]*count[c]*(np.maximum(affinity(a,c),affinity(b,c))-ab)
            for j in np.flatnonzero(gain>0):
                out.append((-float(gain[j]/float(count[r[j]])),int(r[j]),int(p[j]),float(gain[j])))
        return out,len(roots)

    def _seed_index(self):
        """One initial scan, then invalidate and refresh only local root scores.

        Heap entries are lazily discarded when their key no longer matches
        the current score. Cache mutation is memoization, not tree mutation.
        A private heap is used for each search, so branching snapshots work.
        """
        if self._dirty == ():
            return 0
        roots=(range(self.size,len(self.parent)) if self._dirty is None else self._dirty)
        entries,scored=self._score_seeds(roots)
        scores={} if self._seed_scores is None else self._seed_scores.copy()
        heap=list(self._seed_heap)
        for root in roots:
            for inner in self.children[root-self.size]:
                scores.pop((root,int(inner)),None)
        # Entries for former children were removed at publication.
        for entry in entries:
            key=entry[1:3]
            scores[key]=entry; heappush(heap,entry)
        # Bound stale heap growth; no numerical rescoring during compaction.
        if len(heap)>2*len(scores)+1024:
            heap=list(scores.values()); heapify(heap)
        self._seed_scores,self._seed_heap,self._dirty=scores,tuple(heap),()
        return scored

    def _postorder(self, root, exposed):
        """Only the exposed internal cut; opaque frontier units are not visited."""
        order=[]; stack=[root]; frontier=[]; seen=set()
        while stack:
            node=stack.pop()
            if node in seen:
                raise ArithmeticError('repeated cut node')
            seen.add(node)
            if node in exposed:
                order.append(node); stack.extend(map(int,self.children[node-self.size]))
            else:
                frontier.append(node)
        if set(order)!=set(exposed):
            raise ArithmeticError('disconnected cut')
        return reversed(order),frontier

    def _plan(self,root,frontier,exposed,policy,ascents):
        n=self.size; f=np.asarray(sorted(frontier),dtype=np.int64); k=len(f)
        local,pairs=reciprocal(self.count[f],self._sums[f],linkage=policy.linkage)
        # Reuse internal IDs, keeping the scope root stable; match unchanged
        # clades first so mere ID relabeling is not charged as disruption.
        old_clades={}; masks={int(v):1<<i for i,v in enumerate(f)}
        for node in self._postorder(root,exposed)[0]:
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
        counts=list(map(int,self.count[f])); sums=list(self._sums[f]); terms=[]; rewires=[]; edges=mass=0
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
        n=self.size; scored=self._seed_index(); heap=list(self._seed_heap)
        chosen=[]; occupied=set(); visited=set(); tested=pairs=maxf=ascents=attempts=0
        while heap and attempts<policy.max_regions:
            entry=heappop(heap); _,root,inner,_=entry; key=(root,inner)
            if self._seed_scores.get(key)!=entry or key in visited:
                continue
            visited.add(key)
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
        seed_count=len(self._seed_scores)
        if not chosen:
            return Relaxation(self,0,tested,pairs,maxf,0.,0.,ascents,seed_count,0,0,scored)
        result,gain,updated,copied=self._publish(chosen)
        expected=fsum(p.gain for p in chosen)
        net=gain-fsum(p.gain-p.net for p in chosen)
        rounding=max(1e-7,32*np.spacing(max(self.energy,result.energy)))
        if gain<=0 or net<=0 or result.energy>self.energy or not np.isclose(gain,expected,rtol=1e-8,atol=rounding):
            raise ArithmeticError('wave energy verification failed')
        return Relaxation(result,len(chosen),tested,pairs,maxf,gain,net,ascents,seed_count,
                          sum(p.edges for p in chosen),sum(p.moved_mass for p in chosen),scored,updated,copied)

    def _publish(self, plans):
        """Validate and recompute only exposed cuts; preserve boundary CFs.

        Small integer topology/count and scalar term arrays are copied.
        Vector-sum pages are copied only when touched. No full traversal,
        vector copy, or all-node energy reduction on this path.
        """
        n=self.size; result=type(self).__new__(type(self))
        result.size,result.root,result.vectors=n,self.root,self.vectors
        ch,p,count,terms=(a.copy() for a in (self.children,self.parent,self.count,self.terms))
        result.children,result.parent,result.count,result.terms=ch,p,count,terms
        rows={}; affected=set()
        # Plans are disjoint in exposed nodes; an opaque unit may itself be
        # another plan's root. Its count and sum are kept bitwise unchanged.
        for plan in plans:
            if affected & plan.exposed:
                raise ArithmeticError('overlapping exposed cuts')
            affected.update(plan.exposed)
            for node,a,b in plan.rewires:
                if node not in plan.exposed:
                    raise ArithmeticError('rewire outside cut')
                ch[node-n]=a,b
        for plan in plans:
            _,old_frontier=self._postorder(plan.root,plan.exposed)
            order,new_frontier=result._postorder(plan.root,plan.exposed)
            if sorted(old_frontier)!=sorted(new_frontier):
                raise ArithmeticError('cut membership changed')
            local=set(plan.exposed)|set(old_frontier)
            for node in order:
                a,b=map(int,ch[node-n])
                if a not in local or b not in local:
                    raise ArithmeticError('child outside cut')
                p[a]=p[b]=node
                la=rows[a] if a in rows else self._sums[a]
                lb=rows[b] if b in rows else self._sums[b]
                na,nb=int(count[a]),int(count[b]); value=la+lb
                if node==plan.root:
                    if na+nb!=int(self.count[node]) or not np.allclose(value,self._sums[node],rtol=1e-12,atol=1e-12*(na+nb)):
                        raise ArithmeticError('boundary CF changed')
                    # All outside ancestors and nested opaque users keep the
                    # exact previously published aggregate, avoiding drift.
                else:
                    count[node]=na+nb
                    rows[node]=value
                terms[node]=self._term(na,nb,la,lb)
        gain=fsum(float(self.terms[i])-float(terms[i]) for i in sorted(affected))
        result.energy=fsum((self.energy,-gain))
        result._sums,copied=self._sums.replace(rows)
        result._sum_array=result._traversal=None
        for a in (ch,p,count,terms):
            a.setflags(write=False)
        # Any changed child list or CF can influence its own rotation,
        # its parent's rotation and its grandparent's rotation. Follow both
        # ownership versions. Boundary roots keep identical aggregates.
        dirty=set()
        for node in affected:
            for parents in (self.parent,p):
                cursor=node
                for _ in range(3):
                    if cursor<0: break
                    if cursor>=n: dirty.add(cursor)
                    cursor=int(parents[cursor])
        scores=self._seed_scores.copy()
        for root in dirty:
            for inner in self.children[root-n]:
                scores.pop((root,int(inner)),None)
        result._seed_scores=scores; result._seed_heap=self._seed_heap
        result._dirty=tuple(sorted(dirty))
        return result,gain,len(affected),copied
