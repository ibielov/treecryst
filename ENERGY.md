# Energy-driven recombination (experimental)

## Objective

Let each leaf be a unit vector x. Define nonnegative affinity w(i,j)=(1+x_i dot x_j)/2. The objective is the sum of w(i,j) times the number of leaves below their least common ancestor. This is Dasgupta's cost function for similarity-based hierarchical clustering (S. Dasgupta, STOC 2016, [arXiv:1510.05043](https://arxiv.org/abs/1510.05043)) with shifted-cosine similarity; lower is better. For binary node g with children A and B, its contribution is

    E_g = (N_A+N_B) (N_A N_B + L_A dot L_B)/2.

Counts N and raw vector sums L are sufficient. The constant affinity offset is tree-invariant (Dasgupta shows that uniform weights give every binary tree on the same leaves the same cost) for a fixed population of unit-weight leaves and binary topology; it does not change the optimum relative to unshifted cosine, but makes the affinities nonnegative. Avoid comparing absolute energy across different population sizes. Energy is a structural objective, not a semantic quality guarantee. Purity is evaluated independently.

For a local rotation of ((A,B),C), the gain of changing the inner pair to (A,C) follows directly from Dasgupta's cost: only the A-B and A-C pairs change their lowest common ancestor. It is

    G = N_A N_B N_C (S_AC-S_AB),

where S is average shifted cosine affinity. Rotations are seed detectors, not a restriction on the resulting recombination. The seed ranking uses gain divided by the root mass, an engineering prioritization heuristic.

## Bounded recombination

1. Build a heap of positive-energy binary rotation seeds once. Subsequent snapshots invalidate roots affected by changed child lists/CFs, including their old and new parents and grandparents, and refresh only those scores in vectorized pages. Retain the other positive seeds so a previously unsuccessful region can be reconsidered if its wider scope changes.
2. Start with the three frontier units of a positive-energy seed. Each unit is an opaque subtree represented by its CF.
3. Rebuild the cut by reciprocal nearest-neighbor waves, using average cosine or Ward as the proposal generator. Neither is an exact optimizer of the hierarchical energy. Compute the actual old and new affected-node energy.
4. Net gain = raw gain - change_cost * rewired_edges - mass_cost * moved_mass - expansion_cost * (frontier_size - 3 + ascents). Moved mass counts the represented leaf population at each changed parent edge, including repeated representation at different levels. Costs are in objective units and require workload calibration.
5. Expose another internal frontier unit (largest population first), or ascend to a parent and include the neighboring subtree. Stop at the first non-improving measured marginal net gain or hard bound. These are heuristic stopping conditions, not certified upper bounds. The three-unit seed must first justify a change; a larger jointly improving change can be missed.
6. Reuse internal node IDs for unchanged clades first; retain the enclosing scope-root ID. Select nonoverlapping exposed internal sets. Nested scopes can coexist below an opaque frontier unit because its membership and aggregate CF are unchanged. This avoids blocking all descendants of an ancestor proposal.
7. Apply the selected rewires to a new snapshot. Validate each exposed cut is connected and has the same opaque frontier, recompute its CFs and energy terms bottom-up, and verify the actual local energy delta against the planned gain. Preserve scope-root aggregate CFs exactly so outside terms remain unchanged. Refuse if verification fails or energy increases. Original snapshot remains untouched.

The scope limits bound exposed frontier units, attempted regions, and ascents, not the total atomic mass represented by those units. A large subtree can move as a single unit; use mass_cost to discourage that. The change penalty is charged per proposal, not a permanent term added to stored tree energy. Unchanged subtree membership implies unchanged enclosing energy contributions in exact arithmetic. In-memory verification accounts for floating-point rounding.

## Computational boundaries

The reciprocal kernel uses tiled centroid products and updates disjoint reciprocal pairs simultaneously. A local cut with B frontier units has O(B^2 D) pair work per reciprocal wave and O(tile * B) score scratch, plus CF arrays. Repeated cut trials incur additional work. The global constructor is still all-pairs per merge wave and should not be used blindly at large N. The first seed-index construction costs O(ND). Later waves score only dirty roots. Local publication visits exposed internal nodes, copies only touched 128-row vector-sum pages, and updates the energy by the affected-term delta. The immutable public API still copies O(N) scalar/topology arrays, heap/index metadata, and the vector-page directory; this is not a fully sublinear snapshot implementation. Dense sum and DFS entry/end arrays are materialized lazily on explicit access. Region proposal generation is serial; applying several compatible proposals in one wave is not evidence of actual multicore execution. This prototype is binary-only and does not yet support incremental insertion, dirty-region indexing, durable continuation, database transactions, or opaque external CF persistence. No Potts model, annealing, or stochastic acceptance.

Dirty-root invalidation and exposed-cut publication are implemented; the full reconstruction path remains an independent test oracle. Stable no-op snapshots need no seed rescoring on repeated calls, but positive cached seeds can still be reconsidered. This preserves prior priority/selection semantics rather than claiming a new convergence rule. Public counters report seed_rows_scored (rotation candidates numerically evaluated), updated_rows (exposed internal rows recomputed) and copied_sum_rows (vector rows physically copied in touched pages). Further research includes incremental assimilation, penalty calibration, and parallel region execution. A persistent topology/priority index may be useful if the remaining O(N) metadata copies become significant. A future CGE adapter must handle semantic ownership, group type, revision pins, and audit explicitly. The existing scatter-based API is retained and no ARCHER behavior changes.
