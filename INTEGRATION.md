# Integration contract

TreeCryst is independent of any store, embeddings model, executor or queue.
`EnergyTree` is the standalone binary hierarchy API. `recombine` and
`evaluate_cut` expose a narrower, identity-preserving nonbinary adapter
for existing CF hierarchies.

```python
from treecryst import Unit, CutPolicy, recombine

groups = {
    "g1": [Unit("a", 1, (1., 0.), 1.), Unit("b", 1, (0., 1.), 1.)],
    "g2": [Unit("c", 1, (1., 0.), 1.), Unit("d", 1, (0., 1.), 1.)],
}
plan = recombine(groups, parent_mass=4, policy=CutPolicy(max_children=2))
if plan is not None and plan.accepted:
    print(plan.assignments)
```

The input is one bounded selection of nonempty sibling groups under one
existing parent. Each direct member is an opaque unit with a unique ID,
positive atomic count N, raw vector sum L, squared-norm sum Q and type
(atom or group). All units must have the same type and normalized-atom
statistics. Subgroup descendants need not be expanded. The parent mass
must include unexposed sibling groups. The kernel never invents group IDs,
flattens a level, or changes parent membership outside the cut.

Reciprocal average-affinity waves merge units until the existing group count
is reached, respecting the child capacity. Resulting clusters are greedily
matched to existing group IDs by retained mass. The actual n-ary LCA energy
delta is evaluated with a bounded pair matrix using full parent mass for
cross-group pairs, and new group mass for same-group pairs. Within-unit and
outside-cut interactions cancel exactly. Edge, displaced-mass and scope
expansion penalties govern acceptance. A rejected plan or None is not a
proof of global or even local optimality. Capacity-limited greedy merging
may miss a feasible improvement. The caller must pin model space, ensure
canonical ownership, enforce immutable IDs and maximum depth, and perform
transactional revision and energy verification. `evaluate_cut` independently
checks a proposed partition with the same inputs and policy.

This API deliberately does not replace the binary `EnergyTree.relax` engine
or its dirty-region cache. It supports bounded sibling recombination; remote
cross-branch grafts, group creation/deletion, dynamic insertion and adaptive
tensor representations are separate work. The library performs no I/O and
writes to no store.
