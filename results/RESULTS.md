# Benchmark results, 2026-12-17

Reference runs of the commands in [benchmarks/REPRODUCING.md](../benchmarks/REPRODUCING.md), recorded once so the claims in the README can be checked. Raw JSON for every run is in this folder, named `<benchmark>-2026-12-17.json`. Your own runs belong outside the repository.

## Environment

- Cloud Linux VM, 2 vCPUs, 7 GB RAM. Python 3.13.18, NumPy 2.5.3, scikit-learn and SciPy as recorded in each JSON file.
- `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`; `threadpoolctl` limits confirmed in the repair JSON (`pools`).
- Single machine, single process per benchmark, no other workload. Timings are wall-clock; peak memory was not recorded.
- Paired incremental benchmark: the earlier `energy.py`, shipped unchanged as [`benchmarks/baseline/energy_v0.py`](../benchmarks/baseline/README.md) (Git blob `d9a97450`), against the current `treecryst/energy.py` (blob `1ad8cc32`). The benchmark checks the first hash and records both.
- Upstream GRINCH: `iesl/grinch` at commit `80685bf636086744f0a922729f72b190deeebed9`, `src/python/grinch/grinch_alg.py`, blob `748974cfc045ea46dff0e0918f3555becf8b76e4` (checked by the benchmark). Run unmodified, with two environment stand-ins: the benchmark's own stub for an unused `wandb` import, and a pass-through `tqdm` (the package was not installable here; upstream uses it only as a progress bar around `range()` loops, which yields the same items in order). NumPy 2's removed `np.Inf` is aliased to `np.inf` by the benchmark.

## Summary

1. **The primary engine (energy repair) works.** On trees with 20% of leaf positions scrambled, 24 waves of adaptive repair recover 90–96% of the energy gap to the undamaged tree on the synthetic sets and 91% on digits. Dendrogram purity rises from 0.60 to 0.96–0.98 (synthetic) and from 0.49 to about 0.70 (digits; the undamaged tree scores 0.77). Each 512-point repair takes under 1 s.
2. **Adaptive frontiers matter.** At the same 24 waves, the fixed 3-unit frontier reaches 0.74 purity on synthetic data against 0.96–0.98 for adaptive 16/32.
3. **No damage, no work.** On an undamaged tree every mode finds no improving region and changes nothing (`energy-stable`).
4. **The incremental energy engine is exact and faster.** It produces the same trees and work counts as the shipped v0 module (the benchmark fails otherwise) and is 1.9× faster in total at 10k points and 3.1× at 30k (warm waves: 2.2× and 4.0×).
5. **Fast scoring is exact in practice.** Batched direct/Gram scoring is 19–24× faster than the scalar reference on 2,048 candidates, with zero eligibility or acceptance differences (largest gain error 2.3e-13). In every repair case the fast modes made the same moves and produced the same final tree as the scalar reference.
6. **The reference scatter API is weak at this budget.** With 3 rounds of single moves on a shallow tree it never raises its scatter objective and lowers it wherever it moves (3 of 18 cases needed no move), but purity rises by at most 0.02, and on undamaged trees it slips slightly. It is not competitive with upstream GRINCH or Ward on quality here.
7. **Rebuilding is cheaper at this size.** Building a fresh tree (Ward, the undamaged average-linkage tree, or upstream GRINCH) takes 0.004–0.2 s at 512 points and reaches equal or higher purity. Local repair is for keeping a large, persistent tree with stable node identities healthy, not for beating a rebuild on small data. These runs do not show the scale where that trade-off turns.

## Energy repair (primary engine)

Same average-linkage tree, same 20% leaf-position permutation, three seeds per dataset (means shown), 512 points. Repair time includes seed discovery, candidate rebuilds, scope decisions and publication verification. "Energy gap recovered" is the energy drop divided by the gap between the damaged and undamaged trees.


**8 waves, damage 0.2**

| Dataset | Damaged purity | fixed3 purity (s) | adaptive16 purity (s) | adaptive32 purity (s) | adaptive32 energy gap recovered | Undamaged tree purity |
|---|---|---|---|---|---|---|
| separated | 0.599 | 0.666 (0.07) | 0.830 (0.51) | 0.853 (0.57) | 56% | 1.000 |
| overlap | 0.599 | 0.664 (0.07) | 0.819 (0.46) | 0.823 (0.53) | 49% | 1.000 |
| digits | 0.489 | 0.517 (0.06) | 0.605 (0.36) | 0.617 (0.31) | 58% | 0.765 |

**24 waves, damage 0.2**

| Dataset | Damaged purity | fixed3 purity (s) | adaptive16 purity (s) | adaptive32 purity (s) | adaptive32 energy gap recovered | Undamaged tree purity |
|---|---|---|---|---|---|---|
| separated | 0.599 | 0.744 (0.22) | 0.978 (0.87) | 0.984 (0.92) | 96% | 1.000 |
| overlap | 0.599 | 0.741 (0.21) | 0.959 (0.94) | 0.956 (0.90) | 90% | 1.000 |
| digits | 0.489 | 0.573 (0.17) | 0.706 (0.67) | 0.698 (0.60) | 91% | 0.765 |

**Scale (`energy-30k`).** 30,000 random 384-dimensional vectors, balanced tree, 2 waves: 0.30 s after 0.25 s setup, 64 regions, energy down 0.048%. Throughput only: no labels, so no quality claim.

**Paired v0 versus current (`energy-paired-*`).** Identical starting trees and policy, 4 waves, median of 3 repeats, run order alternated between repeats. Warm excludes wave 1, the first full scan of a newly built tree.

| Size | v0 total (s) | Current total (s) | Speed-up | v0 warm (s) | Current warm (s) | Speed-up |
|---|---|---|---|---|---|---|
| 10,000 | 0.603 | 0.315 | 1.9× | 0.452 | 0.205 | 2.2× |
| 30,000 | 1.129 | 0.363 | 3.1× | 0.850 | 0.211 | 4.0× |

After the first wave, the current engine re-scores about 350–530 seed rows per wave instead of all of them, which is where the gain comes from. This measures `EnergyTree.relax` only; the frontier recombination (`recombine`) is benchmarked separately below. An earlier run of the same comparison gave 1.7×/3.4× total and 1.9×/4.4× warm: single-VM timings vary by roughly that much between runs.

## Batched scoring kernel

2,048 candidate moves, 384 dimensions, 32 groups of 16 members; best of 3.

| Mode | Seconds | vs scalar | Max gain error | Decision differences |
|---|---|---|---|---|
| scalar, verified | 1.173 | 1× | 0 | 0 |
| direct, fast | 0.048 | 24× | 2.3e-13 | 0 |
| gram, fast | 0.060 | 19× | 2.3e-13 | 0 |
| direct, verified | 1.137 | 1× | 0 | 0 |

Verified mode reruns the scalar reference, so it is no faster; it exists for correctness-critical use.

## Scatter repair (reference API) and upstream GRINCH

512 points, 16 initial K-means groups, 3 repair rounds, three seeds per dataset (means shown), median of 3 repeats. Upstream GRINCH builds its own binary tree from scratch; ours repairs a shallow fixed-topology tree. These are different tasks, so the comparison shows where each stands, not that one algorithm is better.

**damage 0.2**

| Dataset | Initial purity | Repaired purity | Repair s (scalar / direct / gram) | Traces equal (direct, gram, verified) | Ward purity (s) |
|---|---|---|---|---|---|
| separated | 0.543 | 0.563 | 0.552 / 0.323 / 0.337 | yes, 3/3 | 1.000 (0.016) |
| overlap | 0.540 | 0.558 | 0.592 / 0.376 / 0.387 | yes, 3/3 | 1.000 (0.019) |
| digits | 0.354 | 0.367 | 0.113 / 0.102 / 0.101 | yes, 3/3 | 0.789 (0.004) |

**damage 0, with upstream GRINCH**

| Dataset | Initial purity | Repaired purity | Repair s (scalar / direct / gram) | Traces equal (direct, gram, verified) | Ward purity (s) | Upstream GRINCH purity (s) |
|---|---|---|---|---|---|---|
| separated | 0.944 | 0.942 | 0.290 / 0.042 / 0.041 | yes, 3/3 | 1.000 (0.018) | 1.000 (0.155) |
| overlap | 0.942 | 0.942 | 0.221 / 0.038 / 0.040 | yes, 3/3 | 1.000 (0.018) | 1.000 (0.183) |
| digits | 0.572 | 0.569 | 0.127 / 0.031 / 0.034 | yes, 3/3 | 0.789 (0.005) | 0.699 (0.160) |


## Not covered

Real embedding corpora (for example WordNet), deeper hierarchies that exercise rotations in the scatter API, multi-core execution, peak memory, and hardware other than this VM. Results on other machines will differ.
