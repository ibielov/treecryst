"""Pure NumPy clustering-feature projection; no tree, database or model I/O."""
from dataclasses import dataclass
from math import fsum, isfinite
from operator import index

import numpy as np


@dataclass(frozen=True)
class CFTable:
    """Immutable row-indexed raw counts, vector sums and squared-norm sums."""
    n: np.ndarray
    l: np.ndarray
    q: np.ndarray

    def __post_init__(self):
        raw = np.asarray(self.n)
        if raw.ndim != 1 or raw.dtype.kind not in 'iu' or np.any(raw < 0) or np.any(raw > 2**50):
            raise ValueError('counts must be nonnegative integers <= 2**50')
        n = np.array(raw, dtype=np.int64, copy=True)
        l = np.array(self.l, dtype=np.float64, order='C', copy=True)
        q = np.array(self.q, dtype=np.float64, copy=True)
        if l.ndim != 2 or l.shape[0] != len(n) or not l.shape[1] or q.shape != n.shape:
            raise ValueError('inconsistent CF shapes')
        _dispersion(n, l, q)
        for name, value in (('n', n), ('l', l), ('q', q)):
            value.setflags(write=False)
            object.__setattr__(self, name, value)

    @classmethod
    def from_vectors(cls, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError('vectors must be a matrix')
        return cls(np.ones(len(x), dtype=np.int64), x, np.einsum('ij,ij->i', x, x))


def _dispersion(n, l, q, norm=None):
    if norm is None:
        norm = np.einsum('ij,ij->i', l, l)
    empty = n == 0
    den = np.maximum(n, 1).astype(np.float64)
    d = q / den - norm / den**2
    if (np.any(n < 0) or not np.all(np.isfinite(l)) or not np.all(np.isfinite(q))
            or not np.all(np.isfinite(norm)) or np.any(q < 0)
            or np.any(empty & ((np.abs(q) > 1e-9) | (np.max(np.abs(l), axis=1) > 1e-9)))
            or np.any(~empty & (d < -1e-8))):
        raise ValueError('invalid clustering features')
    return np.where(empty, 0., np.maximum(d, 0.))


@dataclass(frozen=True)
class Projection:
    """One alternative: (group, mover, sign) effects in scalar evaluation order.

    leaf_groups contains immediate parents requiring the leaf dispersion gate.
    Effects for a common ancestor may cancel but remain in the affected set.
    The caller owns structural validation and supplies disjoint mover subtrees.
    """
    effects: tuple[tuple[int, int, int], ...]
    leaf_groups: tuple[int, ...] = ()

    def __post_init__(self):
        effects = tuple(tuple(index(v) for v in effect) for effect in self.effects)
        if not effects or any(len(e) != 3 or min(e[:2]) < 0 or e[2] not in (-1, 1) for e in effects):
            raise ValueError('expected nonempty (group, mover, +/-1) effects')
        leaves = tuple(sorted(set(index(v) for v in self.leaf_groups)))
        if not set(leaves).issubset(g for g, _, _ in effects):
            raise ValueError('leaf groups must be affected groups')
        object.__setattr__(self, 'effects', effects)
        object.__setattr__(self, 'leaf_groups', leaves)


@dataclass(frozen=True)
class Score:
    before: float
    after: float
    eligible: bool

    @property
    def gain(self):
        return self.before - self.after


def _scalar_disp(n, l, q):
    if n < 0 or q < 0 or not isfinite(q) or not all(map(isfinite, l)):
        raise ValueError('invalid projected CF')
    if not n:
        if abs(q) > 1e-9 or any(abs(v) > 1e-9 for v in l):
            raise ValueError('invalid empty CF')
        return 0.
    d = q / n - fsum(v*v for v in l) / n**2
    if not isfinite(d) or d < -1e-8:
        raise ValueError('invalid projected dispersion')
    return max(0., d)


def _scalar(cf, plan, limit, tol):
    before, after = {}, {}
    for g, m, s in plan.effects:
        if g not in before:
            before[g] = after[g] = (int(cf.n[g]), tuple(cf.l[g]), float(cf.q[g]))
        n, l, q = after[g]
        n += s * int(cf.n[m])
        l = tuple(fsum((a, s*b)) for a, b in zip(l, cf.l[m]))
        q = fsum((q, s*cf.q[m]))
        if n == 0:
            if abs(q) > 1e-8 or any(abs(v) > 1e-8 for v in l):
                raise ValueError('removal left inconsistent statistics')
            l, q = (0.,)*len(l), 0.
        if abs(q) < 1e-10:
            q = max(0., q)
        after[g] = n, l, q
    old = {g: _scalar_disp(*before[g]) for g in sorted(before)}
    new = {g: _scalar_disp(*after[g]) for g in sorted(after)}
    ok = all(not (new[g] > limit and new[g] >= old[g]-tol) for g in plan.leaf_groups)
    return Score(fsum(before[g][0]*old[g] for g in old),
                 fsum(after[g][0]*new[g] for g in new), ok)


def _batch(cf, plans, limit, tol, method):
    # Sparse signed segment reduction, including rows whose effects cancel.
    group, candidate, leaf, row, mover, sign = [], [], [], [], [], []
    for i, p in enumerate(plans):
        ids = sorted({g for g, _, _ in p.effects})
        lookup = {g: len(group)+j for j, g in enumerate(ids)}
        group.extend(ids); candidate.extend([i]*len(ids))
        leaf.extend(g in p.leaf_groups for g in ids)
        for g, m, s in p.effects:
            row.append(lookup[g]); mover.append(m); sign.append(s)
    g, c, r, m, s = map(lambda a: np.asarray(a, dtype=np.int64), (group, candidate, row, mover, sign))
    n, l, q = cf.n[g], cf.l[g], cf.q[g]
    # Sort by affected row, retaining the order of effects within each row.
    order = np.argsort(r, kind='stable')
    r, m, s = r[order], m[order], s[order]
    starts = np.r_[0, np.flatnonzero(r[1:] != r[:-1])+1]
    counts = s*cf.n[m]
    nn = n + np.add.reduceat(counts, starts)
    nq = q + np.add.reduceat(s*cf.q[m], starts)
    nl = l + np.add.reduceat(s[:, None]*cf.l[m], starts, axis=0)
    if method == 'gram':
        ug, gi = np.unique(g, return_inverse=True)
        um, mi = np.unique(m, return_inverse=True)
        x = cf.l[um]
        dot = cf.l[ug] @ x.T
        gram = x @ x.T
        norm = np.einsum('ij,ij->i', l, l)
        norm += np.add.reduceat(2*s*dot[gi[r], mi]+gram[mi, mi], starts)
        # Only terms sharing an affected row need cross products. No dense
        # candidate-by-mover incidence matrix or global all-pairs allocation.
        width = int(np.max(np.diff(np.r_[starts, len(r)])))
        for shift in range(1, width):
            same = r[:-shift] == r[shift:]
            np.add.at(norm, r[:-shift][same],
                      2*s[:-shift][same]*s[shift:][same]*gram[mi[:-shift][same], mi[shift:][same]])
    else:
        norm = np.einsum('ij,ij->i', nl, nl)
    # Intermediate empty statistics need the scalar replacement semantics.
    cumulative = np.cumsum(counts)
    offsets = np.r_[0, cumulative[starts[1:]-1]]
    intermediate = n[r] + cumulative - offsets[r]
    sensitive = set(c[r[intermediate <= 0]].tolist()) | set(c[norm < 0].tolist())
    try:
        old = _dispersion(n, l, q)
        new = _dispersion(nn, nl, nq, np.maximum(norm, 0.))
    except ValueError:
        return [_scalar(cf, p, limit, tol) for p in plans]
    bad = np.asarray(leaf) & (new > limit) & (new >= old-tol)
    eligible = np.bincount(c, weights=bad, minlength=len(plans)) == 0
    before = np.bincount(c, weights=n*old, minlength=len(plans))
    after = np.bincount(c, weights=nn*new, minlength=len(plans))
    return [_scalar(cf, p, limit, tol) if i in sensitive else
            Score(float(before[i]), float(after[i]), bool(eligible[i])) for i, p in enumerate(plans)]


def score_projections(cf, projections, *, method='direct', batch_size=128,
                      max_bytes=32*1024**2, max_leaf_dispersion=1., tolerance=1e-8,
                      verify=True):
    """Score alternatives in bounded pages; exact scalar scores when verify=True.

    direct: sparse vectorized signed reductions; gram: tiled group/mover and
    mover/mover products; scalar: independent ordered reference. With verify
    False, scores and leaf decisions are approximate (no certified error bound).
    max_bytes estimates numerical scratch, not a process RSS limit. Input and
    returned results are not included. One oversized candidate raises ValueError.
    """
    if method not in ('direct', 'gram', 'scalar'):
        raise ValueError('unknown scoring method')
    if index(batch_size) < 1 or index(max_bytes) < 1:
        raise ValueError('positive batch and memory bounds required')
    if not isfinite(max_leaf_dispersion) or max_leaf_dispersion < 0 or not isfinite(tolerance) or tolerance <= 0:
        raise ValueError('invalid numerical policy')
    out, page, effects, rows, movers = [], [], 0, 0, set()
    dim = cf.l.shape[1]

    def flush():
        if not page:
            return
        if method == 'scalar':
            scores = [_scalar(cf, p, max_leaf_dispersion, tolerance) for p in page]
        else:
            scores = _batch(cf, page, max_leaf_dispersion, tolerance, method)
            if verify:
                scores = [_scalar(cf, p, max_leaf_dispersion, tolerance) for p in page]
        out.extend(scores)

    def fits(e, k, m):
        base = 8*(4*e*dim + 5*k*dim + 20*(e+k))
        return base + (8*(2*k*m + 2*m*m + 2*m*dim) if method == 'gram' else 0) <= max_bytes

    for p in projections:
        if any(max(g, m) >= len(cf.n) for g, m, _ in p.effects):
            raise ValueError('projection index out of range')
        e, k = len(p.effects), len({g for g, _, _ in p.effects})
        ms = {m for _, m, _ in p.effects}
        if e > 1024 or not fits(e, k, len(ms)):
            raise ValueError('one projection exceeds the scoring bound')
        if page and (len(page) >= batch_size or not fits(effects+e, rows+k, len(movers | ms))):
            flush(); page, effects, rows, movers = [], 0, 0, set()
        page.append(p); effects += e; rows += k; movers.update(ms)
    flush()
    return out
