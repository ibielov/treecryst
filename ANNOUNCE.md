# treecryst 0.1.0: bounded, verified local repair of hierarchical clustering trees

> Repo: https://github.com/ibielov/treecryst · PyPI: https://pypi.org/project/treecryst/

Hierarchical clustering trees degrade. Items are inserted greedily, data drifts, and an early merge that looked right is wrong a few thousand items later. The usual fix is a full rebuild, which costs O(N²) and reassigns every internal node, so anything that refers to those nodes has to be remapped. **treecryst** repairs the tree in place instead. It finds regions whose structure no longer fits the data, rebuilds only those regions, and keeps a change only after verifying that the objective actually improved. Node identities outside the changed regions stay stable. NumPy-only, deterministic, no I/O.

```python
from treecryst import EnergyTree, EnergyPolicy

tree = EnergyTree(vectors, children)   # existing binary tree, or EnergyTree.build(vectors)
policy = EnergyPolicy(max_frontier=16, max_regions=32, max_ascents=2)
for _ in range(24):
    result = tree.relax(policy)
    if not result.regions:
        break                          # nothing improvable within this bounded search
    tree = result.tree                 # new snapshot; the old one is unchanged
```

## Objective

Leaves are unit vectors with nonnegative similarity w(i, j) = (1 + x_i·x_j)/2. The tree is scored by **Dasgupta's cost** (STOC 2016): the sum over all pairs of w(i, j) times the number of leaves under their lowest common ancestor. Lower is better. For a binary node with children A and B, the contribution depends only on BIRCH-style cluster features, count N and vector sum L:

    E = (N_A + N_B) · (N_A·N_B + L_A·L_B) / 2

Any local change can therefore be scored from the cluster features of the affected nodes, without touching individual points. The constant shift in the similarity does not move the optimum (uniform weights give every binary tree the same cost); it only makes the weights nonnegative.

## Method

1. **Seeds.** For a triple ((A, B), C), rotating to ((A, C), B) changes the energy by exactly `G = N_A·N_B·N_C·(S_AC − S_AB)`, where S is the average similarity between subtrees. Positive-gain rotations go into a priority index. They mark where the tree is locally wrong; they do not limit what the repair can do there.
2. **Bounded frontier.** A repair starts from the three subtrees of a seed, each an opaque unit. The cut is rebuilt by reciprocal-nearest-neighbour agglomeration (average or Ward linkage as the proposal generator), and the true energy change of the affected nodes is computed. The proposal generator is not an exact optimizer of the energy; the measured energy decides.
3. **Adaptive growth.** The frontier grows by exposing more units or ascending to the parent, but only while the measured marginal net gain keeps improving. Net gain is the energy gain minus penalties for rewired edges, moved mass and frontier size. Hard limits cap frontier size, ascents and regions per wave.
4. **Verified publication.** Non-overlapping repairs are applied together to a new copy-on-write snapshot. Each exposed cut is checked: same frontier, connected, aggregate cluster features preserved, actual energy delta equal to the planned one. A failed check or an energy increase is refused.
5. **Incremental waves.** After a wave, only roots touched by the change are rescored, and only touched 128-row vector pages are copied. A wave that finds nothing costs almost nothing.

The numerical work of a local cut with B frontier units is O(B²·D) per reciprocal wave, independent of N. The first seed index costs O(N·D), and each published snapshot still copies O(N) topology metadata. Also included: a bounded sibling-cut API for non-binary CF hierarchies, and a batched scoring kernel (sparse direct and tiled Gram backends, exact scalar reference) for graft, exchange and rotation moves under a within-group scatter objective.

## Numbers (reference runs, with caveats)

2-vCPU cloud VM, BLAS pinned to one thread, single timing per case unless stated. Commands and raw JSON: `benchmarks/REPRODUCING.md`, `results/`.

- **Repair quality.** With 20% of leaf positions scrambled, 24 waves recover 90–96% of the energy gap to the undamaged tree on synthetic data and 91% on digits. Dendrogram purity rises from 0.60 to 0.96–0.98 on synthetic data and from 0.49 to about 0.70 on digits (the undamaged tree scores 0.77). Each 512-point repair takes under 1 s.
- **Adaptive frontiers matter.** At the same 24 waves, a fixed three-unit frontier reaches 0.74 purity; adaptive frontiers of 16/32 reach 0.96–0.98.
- **Stable on a good tree.** On an undamaged tree every mode finds nothing to improve and changes nothing.
- **Incremental engine.** Identical trees and work counts to the earlier full-rescan engine, shipped unchanged in `benchmarks/baseline/` and hash-checked: 1.9× faster in total at 10k points and 3.1× at 30k (2.2× and 4.0× after the first wave), median of 3. An earlier run gave 1.7×/3.4×; single-VM timings vary that much.
- **Batched scoring.** 19–24× faster than the scalar reference on 2,048 candidates, with zero eligibility or acceptance differences (largest gain error 2.3e-13).

## Known limitations

- **A rebuild is cheaper on small data.** At 512 points, Ward or the authors' GRINCH builds a tree of equal or better purity in 0.004–0.2 s. treecryst is for keeping a large, long-lived tree with stable node IDs healthy. These benchmarks do not yet show the size at which repair beats a rebuild.
- Binary trees only for the energy engine. No incremental insertion, no multicore execution. The global constructor is all-pairs per merge wave and not meant for large N.
- Stopping rules are heuristics, not certified bounds: a larger jointly improving change can be missed, and penalties need calibration per workload.
- The reference scatter API is weak at small budgets: it raises purity by at most 0.02 in these runs.
- Energy is a structural objective, not a semantic quality guarantee.

## Prior work

The objective is Dasgupta's cost function (STOC 2016). Rotations for repairing incrementally built trees come from PERCH (Kobren et al., KDD 2017), grafts from GRINCH (Monath et al., KDD 2019), cluster features from BIRCH (Zhang et al., SIGMOD 1996), and reciprocal-nearest-neighbour agglomeration is classical (Murtagh, 1983). This package contributes the engineering that combines them: adaptive bounded frontiers, change and mass penalties, the incremental seed index, verified copy-on-write publication, and the batched scoring kernels. Full references are in the README.

## Feedback wanted

- Scale: where does local repair start beating a rebuild on your data and hardware?
- Penalties: workable `change_cost` / `mass_cost` / `expansion_cost` values for embeddings other than 384-dim sentence models.
- Non-binary trees: does the sibling-cut API (`recombine`, `evaluate_cut`) fit how your hierarchy is stored?
- Incremental insertion: would you use repair together with streaming inserts (for example after a BIRCH-style placement pass)?

Install: `pip install treecryst` · Source, benchmarks and issue tracker: https://github.com/ibielov/treecryst · Requires Python >= 3.10, NumPy >= 1.24.
