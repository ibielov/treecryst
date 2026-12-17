"""Immutable forest topology and GRINCH-style local repair planning."""
from dataclasses import dataclass
from itertools import islice
from math import fsum, isfinite
from operator import index

import numpy as np

from .core import CFTable, Projection, Score, _scalar_disp, score_projections


@dataclass(frozen=True, order=True)
class Move:
    kind: str
    assignments: tuple[tuple[int, int], ...]

    def __post_init__(self):
        pairs = tuple(sorted((index(a), index(b)) for a, b in self.assignments))
        if self.kind not in ('graft', 'exchange', 'rotation') or len(pairs) != (1 if self.kind == 'graft' else 2):
            raise ValueError('invalid move kind or arity')
        if len({a for a, _ in pairs}) != len(pairs):
            raise ValueError('duplicate mover')
        object.__setattr__(self, 'assignments', pairs)


@dataclass(frozen=True)
class SearchResult:
    best: Move | None
    score: Score | None
    evaluated: int
    complete: bool
    exact: bool


class Hierarchy:
    """Read-only snapshot by convention; row IDs fixed, parent=-1 for roots.

    Group children must be homogeneous.

    Supply CFs for terminal rows; group rows are recomputed bottom-up from
    children. A terminal CF can describe an indivisible preaggregated item.
    No persistence, embedding model, or concurrent writer is managed here.
    """
    def __init__(self, parent, groups, cf, *, immutable=(), max_children=32, max_depth=32):
        self.parent = tuple(index(p) for p in parent)
        self.groups = tuple(bool(g) for g in groups)
        size = len(self.parent)
        self.max_children, self.max_depth = index(max_children), index(max_depth)
        self.immutable = frozenset(index(i) for i in immutable)
        if (len(cf.n) != size or len(self.groups) != size or self.max_children < 1 or self.max_depth < 1
                or any(p < -1 or p >= size for p in self.parent)
                or any(i < 0 or i >= size for i in self.immutable)):
            raise ValueError('invalid topology or bounds')
        children = [[] for _ in range(size)]
        paths = []
        for i, p in enumerate(self.parent):
            if p >= 0:
                if not self.groups[p]:
                    raise ValueError('atomic row cannot own children')
                children[p].append(i)
            paths.append(self._path(i))
        self.children = tuple(tuple(c) for c in children)
        self.paths = tuple(paths)
        if any(len(c) > self.max_children or len({self.groups[i] for i in c}) > 1 for c in children):
            raise ValueError('fanout or mixed children')
        n, l, q = cf.n.copy(), cf.l.copy(), cf.q.copy()
        height = [0]*size
        for i in sorted(range(size), key=lambda i: -len(paths[i])):
            if self.groups[i]:
                c = children[i]
                count = sum(int(n[j]) for j in c)
                if count > 2**50:
                    raise ValueError('aggregate count exceeds CF bound')
                n[i] = count
                l[i] = np.sum(l[c], axis=0)
                q[i] = np.sum(q[c])
                height[i] = max((height[j]+1 for j in c), default=0)
        self.cf = CFTable(n, l, q)
        self.height = tuple(height)

    @classmethod
    def from_vectors(cls, parent, groups, vectors, **kwargs):
        """vectors contains one row per terminal in ascending row-ID order."""
        groups = tuple(groups)
        atoms = np.flatnonzero(np.logical_not(groups))
        cf = CFTable.from_vectors(vectors)
        if len(atoms) != len(cf.n):
            raise ValueError('one vector per terminal required')
        n = np.zeros(len(groups), dtype=np.int64)
        l = np.zeros((len(groups), cf.l.shape[1])); q = np.zeros(len(groups))
        n[atoms], l[atoms], q[atoms] = cf.n, cf.l, cf.q
        return cls(parent, groups, CFTable(n, l, q), **kwargs)

    def _path(self, child, mapping=None):
        mapping = {} if mapping is None else mapping
        seen, path = {child}, []
        p = mapping.get(child, self.parent[child])
        while p >= 0:
            if p in seen or len(path) >= self.max_depth:
                raise ValueError('cycle or depth bound')
            seen.add(p); path.append(p)
            p = mapping.get(p, self.parent[p])
        return tuple(path)

    def plan(self, move):
        """Return sparse effects, or None for structurally inadmissible moves."""
        pairs = move.assignments
        mapping = dict(pairs)
        for child, target in pairs:
            if (min(child, target) < 0 or max(child, target) >= len(self.parent)
                    or child in self.immutable or child == target):
                return None
            source = self.parent[child]
            if source < 0 or source == target or not self.groups[target] or not self.cf.n[child]:
                return None
            if any(other in self.paths[child] for other in mapping):
                return None  # overlapping movers are not independent CFs
        a, b = pairs[0]
        if move.kind == 'graft':
            if len(self.paths[b]) != len(self.paths[self.parent[a]]):
                return None
        elif move.kind == 'exchange':
            x, y = pairs[1]
            if (self.parent[a] != y or self.parent[x] != b or self.groups[a] != self.groups[x]
                    or len(self.paths[b]) != len(self.paths[y])):
                return None
        else:
            x, y = pairs[1]
            # One subtree moves up to its grandparent, the uncle down to its parent.
            def rotation(c, dst, uncle, down):
                return (self.groups[c] and self.groups[uncle] and self.parent[c] == down
                        and self.parent[down] == dst and self.parent[uncle] == dst)
            if not (rotation(a, b, x, y) or rotation(x, y, a, b)):
                return None
        effects, affected = [], set()
        for child, target in pairs:
            try:
                path = self._path(child, mapping)
            except ValueError:
                return None
            if len(path)+self.height[child] > self.max_depth:
                return None
            effects.extend((g, child, -1) for g in self.paths[child])
            effects.extend((g, child, 1) for g in path)
            affected.update((self.parent[child], target))
        leaves = []
        for g in sorted(affected):
            final = (set(self.children[g])-mapping.keys()) | {c for c, p in pairs if p == g}
            types = {self.groups[c] for c in final}
            if len(final) > self.max_children or len(types) > 1:
                return None
            if types == {False}:
                leaves.append(g)
        return Projection(tuple(effects), tuple(leaves))

    def candidates(self, movers=None, destinations=None):
        """Generate alternatives; destinations maps mover IDs to shortlisted groups.

        Without shortlists, all groups are considered. Caller should bound
        large searches or supply routing results. Invalid moves are filtered
        by plan(), not by this enumeration.
        """
        movers = range(len(self.parent)) if movers is None else sorted(set(movers))
        groups = tuple(i for i, g in enumerate(self.groups) if g)
        for c in movers:
            if c < 0 or c >= len(self.parent):
                raise ValueError('mover index out of range')
            source = self.parent[c]
            if source < 0 or c in self.immutable:
                continue
            targets = groups if destinations is None else sorted(set(destinations.get(c, ())))
            for g in targets:
                if g < 0 or g >= len(self.parent):
                    raise ValueError('destination index out of range')
                if g == source or not self.groups[g]:
                    continue
                yield Move('graft', ((c, g),))
            for g in targets:
                if g == source or not self.groups[g]:
                    continue
                if len(self.paths[g]) == len(self.paths[source]):
                    for peer in self.children[g]:
                        if peer != c and self.groups[peer] == self.groups[c]:
                            yield Move('exchange', ((c, g), (peer, source)))
            grand = self.parent[source]
            if self.groups[c] and grand >= 0:
                for uncle in self.children[grand]:
                    if uncle != source and self.groups[uncle]:
                        yield Move('rotation', ((c, grand), (uncle, source)))

    def search(self, moves=None, *, required_gain=1e-8, max_evaluations=1024,
               method='direct', verify=True, batch_size=128, **kwargs):
        """Evaluate alternatives without mutation; incomplete is not convergence.

        Exact mode uses scalar scores for every admitted candidate. Approximate
        mode validates the selected move with scalar arithmetic but cannot
        guarantee the global best or exact completeness of eligibility.
        The evaluation limit counts unique signatures including rejections.
        """
        if not isfinite(required_gain) or required_gain < 0 or index(max_evaluations) < 1 or index(batch_size) < 1:
            raise ValueError('invalid search bounds')
        seen, best, best_score = set(), None, None
        complete, evaluated = True, 0
        iterator = iter(self.candidates() if moves is None else moves)
        while raw := list(islice(iterator, batch_size)):
            page, plans = [], []
            for move in raw:
                if move.assignments in seen:
                    continue
                if evaluated >= max_evaluations:
                    complete = False
                    break
                seen.add(move.assignments); evaluated += 1
                plan = self.plan(move)
                if plan is not None:
                    page.append(move); plans.append(plan)
            scores = score_projections(self.cf, plans, method=method, verify=verify,
                                       batch_size=batch_size, **kwargs)
            for move, plan, score in zip(page, plans, scores):
                if not verify and method != 'scalar':
                    if not score.eligible or score.gain <= required_gain:
                        continue
                    # Verify every approximate contender before selection.
                    score = score_projections(self.cf, [plan], method='scalar', **kwargs)[0]
                if score.eligible and score.gain > required_gain and (best is None or (-score.gain, move) < (-best_score.gain, best)):
                    best, best_score = move, score
            if not complete:
                break
        return SearchResult(best, best_score, evaluated, complete, verify or method == 'scalar')

    def apply(self, move, *, required_gain=1e-8, **kwargs):
        """Return a new snapshot after one exactly verified improving move."""
        if not isfinite(required_gain) or required_gain < 0:
            raise ValueError('invalid gain threshold')
        plan = self.plan(move)
        if plan is None:
            raise ValueError('inadmissible move')
        score = score_projections(self.cf, [plan], method='scalar', **kwargs)[0]
        if not score.eligible or score.gain <= required_gain:
            raise ValueError('move does not clear the policy deadband')
        parent = list(self.parent)
        for child, target in move.assignments:
            parent[child] = target
        result = Hierarchy(parent, self.groups, self.cf, immutable=self.immutable,
                           max_children=self.max_children, max_depth=self.max_depth)
        # Recomputed state must also clear the threshold. The original tree
        # remains unchanged if numerical verification fails.
        affected = sorted({g for g, _, _ in plan.effects})
        after = fsum(int(result.cf.n[g])*_scalar_disp(int(result.cf.n[g]),
                     result.cf.l[g], float(result.cf.q[g])) for g in affected)
        if score.before-after <= required_gain:
            raise ValueError('recomputed gain does not clear the policy deadband')
        tol = kwargs.get('tolerance', 1e-8)
        limit = kwargs.get('max_leaf_dispersion', 1.)
        for g in plan.leaf_groups:
            old = _scalar_disp(int(self.cf.n[g]), self.cf.l[g], float(self.cf.q[g]))
            new = _scalar_disp(int(result.cf.n[g]), result.cf.l[g], float(result.cf.q[g]))
            if new > limit and new >= old-tol:
                raise ValueError('recomputed leaf violates dispersion policy')
        return result
