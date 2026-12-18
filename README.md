# TreeCryst

**Bounded, verified local repair of hierarchical clustering trees.** A standalone NumPy library that improves an existing hierarchy instead of rebuilding it. The primary engine lowers Dasgupta's cost (2016), with shifted-cosine similarity, through bounded local recombination over BIRCH-style cluster features, and verifies every change before publishing it. The objective, the cluster features and the graft/rotation moves come from prior work (see [Prior art and attribution](#prior-art-and-attribution)); the bounded recombination engine is this package's contribution. The earlier scatter-based, GRINCH-inspired experiments remain available as reference APIs, not the primary algorithm. The name refers to recrystallization, used as a metaphor only: there is no physical or Potts model inside.

Install: `pip install treecryst`.

For integration with nonbinary CF hierarchies, use the bounded sibling-cut API described in [INTEGRATION.md](https://github.com/ibielov/treecryst/blob/main/INTEGRATION.md). The binary `EnergyTree` engine remains available for standalone construction and adaptive relaxation.

## Reference scatter engine and existing API

NumPy-only batched CF scoring and local hierarchy repair. Inspired by GRINCH-style grafts, exchanges and rotations; this is **not** a reproduction of the published GRINCH algorithm, a streaming insertion algorithm, or a drop-in replacement for another clustering package. It operates on an existing hierarchy and optimizes the sum of within-group scatter over affected ancestors.

Python >=3.10, NumPy >=1.24. From this directory: `pip install .`. Depends only on NumPy. Alpha: the API may change before 1.0.

## Quick start

```python
from treecryst import Hierarchy, Move

# Row 0 is the root, 1 and 2 are groups, 3..6 are terminal items.
tree = Hierarchy.from_vectors(
    [-1, 0, 0, 1, 1, 2, 2], [True]*3 + [False]*4,
    [[1., 0.], [-1., 0.], [-1., 0.], [1., 0.]],
)
result = tree.search(method="scalar")  # exact reference scores
if result.complete and result.best is not None:
    repaired = tree.apply(result.best)  # returns a new tree; original unchanged
    print(result.best, result.score.gain)
```

Use `tree.candidates(movers=..., destinations=...)` to provide bounded routing shortlists, or pass explicit `Move` objects to `tree.search`. Row IDs are integer indices; roots have parent -1. Inputs are treated as read-only snapshots. Groups must have homogeneous children and obey capacity and depth bounds. The constructor recomputes group CFs from terminal CFs. `CFTable` also accepts indivisible aggregate terminal items with counts greater than one. Raw vectors are not automatically normalized; normalize if cosine-space semantics are desired. Empty groups are retained, not retired; persistence and retirement belong to the caller.

## Numerical kernel

`CFTable(n, l, q)` stores raw sufficient statistics. `Projection(effects, leaf_groups)` describes one alternative as ordered `(group_row, mover_row, sign)` tuples, including every affected ancestor. The caller must supply valid topology and disjoint moved subtrees when using the low-level kernel. The `Hierarchy.plan` method builds those effects and checks cycle, depth, type, fanout, ownership and move-specific restrictions. The two batch backends are interchangeable:

- `direct`: sparse signed NumPy reductions and rowwise dot products.
- `gram`: bounded group/mover and mover/mover matrix products, including cross terms for simultaneous moves.
- `scalar`: ordered `math.fsum` reference, including intermediate-empty normalization.

```python
from treecryst import score_projections
plans = [tree.plan(Move('exchange', ((4, 2), (6, 1))))]
fast = score_projections(tree.cf, plans, method='gram', verify=False)
exact = score_projections(tree.cf, plans, method='gram', verify=True)
```

`verify=True` (default) returns reference scores for every alternative after running the selected batch kernel; it does **not** promise a speedup. Use `method='scalar'` to avoid shadow work when exact scoring is required. `verify=False` opts into floating-point approximate eligibility and ranking; there is no certified error bound. Intermediate empty statistics and detected numerical problems fall back to scalar. `Hierarchy.search(verify=False)` scalar-verifies every approximately eligible improving contender, but can miss a contender rejected by approximate arithmetic; its `exact` flag is false. `apply` validates the move and recomputed objective before returning a new snapshot. It does not certify that a partial search found the best move. Do not publish a partial result as convergence; `complete=False` means the candidate budget was exhausted. Completion is relative to the supplied candidate set, not a global optimum.

`batch_size` and `max_bytes` bound numerical scratch per page (not total process RSS or the input/output arrays); an individually oversized projection raises. `max_evaluations` bounds unique move signatures including structural rejections. There is no wall-clock cancellation or durable continuation in this standalone package. Use an external scheduler and revalidate snapshots before publishing to a mutable store. See [THEORY.md](https://github.com/ibielov/treecryst/blob/main/THEORY.md) for derivation and limitations.

## Validation and benchmarking

```
python -m unittest test_scatter -v
OPENBLAS_NUM_THREADS=1 python benchmarks/bench_scoring.py --count 2048
```

The benchmark compares identical plans against the scalar reference, reports setup and scoring separately, includes verified scoring overhead, and reports numeric and acceptance differences. Set BLAS thread limits before importing NumPy, especially when using multiple processes. Local kernel timing does not imply an end-to-end application speedup.

## Prior art and attribution

TreeCryst combines published ideas. None of the following is claimed as new here:

- **Objective.** The energy in [ENERGY.md](https://github.com/ibielov/treecryst/blob/main/ENERGY.md) is Dasgupta's cost function: the sum over pairs of their similarity times the number of leaves under their lowest common ancestor. S. Dasgupta, *A cost function for similarity-based hierarchical clustering*, STOC 2016 ([arXiv:1510.05043](https://arxiv.org/abs/1510.05043)). The similarity used here is shifted cosine, (1 + cos)/2. The local rotation gain follows from the same cost.
- **Tree moves.** Rotations to repair an incrementally built tree come from PERCH: A. Kobren, N. Monath, A. Krishnamurthy, A. McCallum, *A Hierarchical Algorithm for Extreme Clustering*, KDD 2017 ([arXiv:1704.01858](https://arxiv.org/abs/1704.01858)). Grafts and rotations under general linkage come from GRINCH: N. Monath, A. Kobren, A. Krishnamurthy, M. Glass, A. McCallum, *Scalable Hierarchical Clustering with Tree Grafting*, KDD 2019 ([doi:10.1145/3292500.3330929](https://doi.org/10.1145/3292500.3330929)). This package is not a reproduction of either algorithm.
- **Cluster features.** The (N, L, Q) sufficient statistics come from BIRCH: T. Zhang, R. Ramakrishnan, M. Livny, *BIRCH: An Efficient Data Clustering Method for Very Large Databases*, SIGMOD 1996.
- **Proposal generator.** Reciprocal-nearest-neighbor agglomeration with average or Ward linkage is a classical technique (see F. Murtagh, *A survey of recent advances in hierarchical clustering algorithms*, The Computer Journal, 1983). The scatter objective of the reference API is the within-group sum of squares used by Ward's method.

What this package contributes is engineering around those pieces: frontiers that grow only while the measured marginal net gain improves; change, mass and expansion penalties; a cached rotation-seed index that rescores only roots touched by a change; copy-on-write publication that verifies each local energy change before it is applied; and batched direct and Gram CF scoring with the cross terms simultaneous moves require. These are offered as an implementation, not as a claim that no similar method exists.

No third-party source code is included. The GRINCH comparison benchmark loads the authors' file from a local path the user supplies, at a pinned commit, from their Apache-2.0 repository.

License: Apache-2.0, matching the sibling batched-birch project.

For matched full repair, dendrogram purity, and a pinned comparison against the original authors' GRINCH, see [benchmarks/REPRODUCING.md](https://github.com/ibielov/treecryst/blob/main/benchmarks/REPRODUCING.md). A reference run with all results and caveats is in [results/RESULTS.md](https://github.com/ibielov/treecryst/blob/main/results/RESULTS.md).

## Experimental energy-driven hierarchy relaxation

The new binary-tree engine is an alternative to the original scatter-based forest API. It uses nonnegative shifted cosine affinity and a hierarchical LCA-mass objective. It discovers unstable regions, expands their frontier only while observed marginal net energy gain improves, and commits compatible local recombinations in one immutable-snapshot wave.

```python
from treecryst import EnergyTree, EnergyPolicy

tree = EnergyTree.build(vectors, linkage="average")
policy = EnergyPolicy(max_frontier=16, max_regions=32, max_ascents=2,
                      change_cost=.01, mass_cost=0., expansion_cost=.01)
for _ in range(24):
    result = tree.relax(policy)
    if not result.regions:
        break  # no selected improvement in this bounded search, not global convergence
    tree = result.tree
```

Alternatively supply the existing binary tree as `EnergyTree(vectors, children)`: leaves are rows 0..N-1, children row j describes internal node N+j. Input vectors are unit normalized; zero or nonfinite vectors are refused. The existing `Hierarchy` API remains unchanged. See [ENERGY.md](https://github.com/ibielov/treecryst/blob/main/ENERGY.md) for the derivation, scope semantics, complexity and limitations. No claim of equivalence with the original GRINCH algorithm.

The relaxation engine now caches rotation priorities and publishes only affected CF rows. `Relaxation.seed_rows_scored`, `updated_rows`, and `copied_sum_rows` distinguish numerical work from copy-on-write page cost. The original snapshot remains immutable; dense `sum` and traversal arrays are computed lazily when requested.
