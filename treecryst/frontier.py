"""Bounded, identity-preserving recombination of nonbinary sibling groups.

The caller supplies current additive CFs for opaque direct members, never the
atomic descendants of a subgroup. This module owns no database or scheduler.
"""
from dataclasses import dataclass
from math import fsum, isfinite
from operator import index
import numpy as np


@dataclass(frozen=True)
class Unit:
    key: str
    n: int
    l: tuple
    q: float
    kind: str = 'atom'


@dataclass(frozen=True)
class CutPolicy:
    max_frontier: int = 64
    max_groups: int = 4
    max_children: int = 32
    max_leaf_dispersion: float = 1.
    min_gain: float = 1e-8
    change_cost: float = .01
    mass_cost: float = 0.
    expansion_cost: float = .01

    def __post_init__(self):
        for name, low in [('max_frontier', 2), ('max_groups', 2), ('max_children', 2)]:
            if isinstance(getattr(self, name), bool) or index(getattr(self, name)) < low:
                raise ValueError('invalid cut bound: ' + name)
        for name in ('max_leaf_dispersion','min_gain','change_cost','mass_cost','expansion_cost'):
            v = getattr(self, name)
            if not isfinite(v) or v < 0:
                raise ValueError('invalid cut penalty: ' + name)
        if self.max_leaf_dispersion > 1 or self.min_gain == 0:
            raise ValueError('invalid dispersion or gain bound')


@dataclass(frozen=True)
class CutPlan:
    # Stable group IDs, sorted member IDs; never a new semantic group.
    memberships: tuple
    assignments: tuple  # (child, old parent, new parent)
    before: float
    after: float
    gain: float
    net_gain: float
    accepted: bool
    pair_scores: int
    rejection: str = ''


def _inputs(groups, parent_mass, policy):
    slots = sorted(groups)
    if not 2 <= len(slots) <= policy.max_groups:
        raise ValueError('cut group bound exceeded')
    rows = sorted(
        ((u, g) for g in slots for u in groups[g]), key=lambda p:p[0].key)
    if not len(slots) <= len(rows) <= policy.max_frontier or any(not groups[g] for g in slots):
        raise ValueError('cut frontier bound exceeded or empty slot')
    units, owners = zip(*rows)
    keys = [u.key for u in units]
    if len(set(keys)) != len(keys) or set(keys) & set(slots):
        raise ValueError('duplicate or overlapping frontier identity')
    if any(not isinstance(k, str) or not k for k in keys+slots):
        raise ValueError('invalid identity')
    if len({u.kind for u in units}) != 1 or units[0].kind not in ('atom','group'):
        raise ValueError('mixed member types cannot share a cut')
    if any(isinstance(u.n, bool) or index(u.n) < 1 or u.n > 2**50
           or (u.kind=='atom' and u.n!=1) for u in units):
        raise ValueError('invalid CF mass')
    n = np.array([u.n for u in units], dtype=np.int64)
    l = np.asarray([u.l for u in units], dtype=np.float64)
    q = np.asarray([u.q for u in units], dtype=np.float64)
    if (l.ndim != 2 or not l.shape[1] or not np.all(np.isfinite(l))
            or not np.all(np.isfinite(q)) or np.any(np.abs(q-n)>1e-8*np.maximum(1,n))
            or np.any(np.linalg.norm(l,axis=1)>n*(1+1e-8))):
        raise ValueError('expected normalized-atom raw CFs')
    if isinstance(parent_mass,bool) or not sum(map(int,n)) <= index(parent_mass) <= 2**50:
        raise ValueError('invalid enclosing parent mass')
    owner = np.array([slots.index(g) for g in owners])
    # The matrix contains exact aggregate shifted cosine affinities. No
    # normalized child centroid is substituted for a raw sum.
    w = .5*(n.astype(float)[:,None]*n[None,:]+l@l.T)
    np.fill_diagonal(w,0.)
    return slots,keys,units,owner,n,l,q,w


def evaluate_cut(groups, memberships, *, parent_mass, policy=CutPolicy()):
    """Check an externally proposed partition and its exact local energy delta.

    Interactions internal to opaque units and with all unexposed siblings
    cancel. Cross-group pairs use the FULL enclosing parent's mass.
    """
    slots,keys,units,old,n,l,q,w = _inputs(groups,parent_mass,policy)
    if set(memberships)!=set(slots):
        raise ValueError('group identities must remain unchanged')
    mapping = [(key,g) for g in slots for key in memberships[g]]
    if sorted(key for key,_ in mapping)!=keys:
        raise ValueError('frontier membership must be conserved exactly')
    owners = dict(mapping); new = np.array([slots.index(owners[k]) for k in keys])
    rejection = ''
    def mass_and_disp(mask):
        count = int(n[mask].sum()); total = l[mask].sum(axis=0)
        return count, max(0.,float(q[mask].sum()/count-total@total/count**2))
    def weights(owner):
        masses = np.bincount(owner, weights=n, minlength=len(slots))
        return np.where(owner[:,None]==owner[None,:],masses[owner,None],float(parent_mass))
    for i in range(len(slots)):
        mask = new==i
        if not 1 <= int(mask.sum()) <= policy.max_children:
            rejection = 'capacity'
        elif units[0].kind=='atom':
            _,disp = mass_and_disp(mask)
            _,old_disp = mass_and_disp(old==i)
            if disp>policy.max_leaf_dispersion and disp>=old_disp-1e-8:
                rejection = rejection or 'leaf_dispersion'
    tri = np.triu_indices(len(keys),1)
    a,b = weights(old)[tri],weights(new)[tri]; pair = w[tri]
    before,after = fsum(a*pair),fsum(b*pair)
    gain = fsum((a-b)*pair)
    moves = tuple((k,slots[i],slots[j]) for k,i,j in zip(keys,old,new) if i!=j)
    moved_mass = sum(int(n[i]) for i in np.flatnonzero(old!=new))
    net = gain-policy.change_cost*len(moves)-policy.mass_cost*moved_mass-policy.expansion_cost*(len(slots)-2)
    rejection = rejection or ('unchanged' if not moves else 'insufficient_gain' if net <= policy.min_gain else '')
    return CutPlan(tuple((g,tuple(sorted(memberships[g]))) for g in slots),moves,before,after,gain,net,
                   not rejection,len(pair),rejection)


def recombine(groups, *, parent_mass, policy=CutPolicy(), check_budget=None):
    """Reciprocal average-affinity waves, stopped at the existing slot count.

    Merges are capacity limited. Infeasible greedy constructions return None;
    they are not a proof that no admissible partition exists. A deterministic
    mass-retention match assigns the resulting clusters to existing IDs.
    """
    slots,keys,units,old,n,l,q,w = _inputs(groups,parent_mass,policy)
    k,b = len(slots),len(keys)
    clusters = [(i,) for i in range(b)]
    while len(clusters)>k:
        if check_budget is not None:
            check_budget()
        incidence = np.zeros((len(clusters),b))
        for i,c in enumerate(clusters):
            incidence[i,list(c)] = 1.
        masses = incidence@n; counts = incidence.sum(axis=1)
        mu = (incidence@l)/masses[:,None]
        affinity = .5*(1.+mu@mu.T)
        affinity[counts[:,None]+counts[None,:]>policy.max_children] = -np.inf
        np.fill_diagonal(affinity,-np.inf)
        nearest = np.argmax(affinity,axis=1)
        pairs = [(i,int(j)) for i,j in enumerate(nearest) if i<j and nearest[j]==i and np.isfinite(affinity[i,j])]
        pairs.sort(key=lambda p:(-affinity[p],p))
        if not pairs:
            i,j = np.unravel_index(np.argmax(affinity),affinity.shape)
            if not np.isfinite(affinity[i,j]):
                return None
            pairs = [(int(i),int(j))]
        pairs = pairs[:len(clusters)-k]
        taken = {i for p in pairs for i in p}
        clusters = sorted([c for i,c in enumerate(clusters) if i not in taken]+[
            tuple(sorted(clusters[i]+clusters[j])) for i,j in pairs])
    retain = np.array([[sum(int(n[i]) for i in c if old[i]==g) for g in range(k)] for c in clusters])
    assigned = {}; used = set()
    for _,i,g in sorted((-int(retain[i,g]),i,g) for i in range(k) for g in range(k)):
        if i not in assigned and g not in used:
            assigned[i]=g; used.add(g)
    memberships = {slots[assigned[i]]:tuple(keys[j] for j in c) for i,c in enumerate(clusters)}
    if check_budget is not None:
        check_budget()
    return evaluate_cut(groups,memberships,parent_mass=parent_mass,policy=policy)
