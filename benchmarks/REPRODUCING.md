# Reproducible GRINCH comparisons

The public library is a CF-based local repair algorithm, not a reproduction of the original incremental GRINCH. Separate **matched repair** performance from **whole-pipeline** performance and quality.

## Install benchmark extras

```sh
pip install -e '.[bench]'
python -m unittest test_scatter -v
python -m unittest discover -s benchmarks -p test_bench_repair.py -v
```

Run the numerical benchmark first (identical preplanned alternatives):

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/bench_scoring.py
```

Run matched complete local repairs, with deliberately damaged initial memberships (20% of indices are selected and their memberships permuted without using the evaluation labels):

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/bench_repair.py --damage .2 --repeats 3 --checkpoint local.jsonl > local.json
```

The default benchmark uses 512 observations, 16 initial K-means groups, three seeds, synthetic 384-dimensional data at two noise levels, and sampled handwritten digits (64 dimensions). Labels are used only for metrics. The name "overlap" denotes the higher-noise generator, not proof of overlap; high-dimensional samples may remain readily separable. Identical immutable initial trees are used for all four modes. Each repair round selects four movers by centroid-similarity gap, two destinations per mover, enumerates all corresponding grafts and exchanges and validates a complete shortlisted search before applying one improvement. Default three repair rounds are a finite work budget, not convergence. The timing includes shortlist construction, topology planning, scoring, scalar rechecks and tree application, but excludes quality calculation and shared initialization. Rotations require deeper trees; these shallow-tree repair workloads do not exercise them. Exact reference, direct and Gram approximate fast modes and direct fully verified mode are timed separately. Candidate traces, final parents, objective scatter, ARI and dendrogram purity are recorded. The fast modes are not certified exact, even when traces agree.

## Original authors' Python implementation

Source: Monath et al., KDD 2019, [Scalable Hierarchical Clustering with Tree Grafting](https://doi.org/10.1145/3292500.3330929), [repository](https://github.com/iesl/grinch).

```sh
git clone https://github.com/iesl/grinch.git /tmp/iesl-grinch
git -C /tmp/iesl-grinch checkout 80685bf636086744f0a922729f72b190deeebed9
git -C /tmp/iesl-grinch show HEAD:src/python/grinch/grinch_alg.py > /tmp/grinch_alg.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/bench_repair.py --damage 0 --repeats 3 --upstream-source /tmp/grinch_alg.py --checkpoint comparison.jsonl > comparison.json
```

The adapter checks the exact Git blob SHA, uses the authors' Python source with centroid normalization l2, dot similarity, default 100 rotate/graft caps, and an allocation sized to input. It uses float32 as the upstream code expects, while our library uses float64. No numerical algorithm is modified: NumPy 2's removed Inf name is temporarily restored as an alias for inf; an unused wandb import can be stubbed if the optional package is absent (the pinned file has no active calls to it). No source is vendored and no external code is downloaded by the benchmark itself. Use the exact blob bytes (no line-ending conversion).

For the external comparison use **damage 0**, include our one-time K-means/CF initialization plus the median repair duration, and compare the result against the median upstream constructor/build duration. Inputs are identical before dtype conversion. Upstream constructs a binary dendrogram; ours starts with a shallow, fixed group topology. Dendrogram purity is measured on both outputs using the same label-pair/LCA metric, including the root. Ward is an additional independent quality/time reference; its time covers linkage construction, not flat cutting or metric evaluation. ARI is reported for our leaf assignments and Ward's fixed-count cut, not an unmatched upstream partition. No claim of algorithmic equivalence or identical quality is justified by these timings. The default three-round limit can stop early or leave repairs available. Sweep --rounds and --groups and report speed at comparable purity, not simply at a faster but lower-quality endpoint.

## Scale and reproducibility

Use --size, --datasets, --seeds, --rounds, --repeats to sweep conditions. Digits has 1,797 samples, so use synthetic cases for larger sizes. --checkpoint appends each completed case to JSONL; use a new file for each run and retain partial results if a process times out. Do not interpret unfinished cases as completed. Run separate processes for large cases, record peak RSS with the OS, repeat on the same hardware, keep BLAS threads fixed, and report the initializer and repair stages separately. Current JSON includes dependency and BLAS information, all repetition times, move traces and quality. Repeat initialization separately if its timing dominates. For production evaluation add deeper hierarchies, group moves/rotations, real embedding corpora and larger samples; no WordNet corpus is bundled. One published reference run is in [results/](../results/RESULTS.md); keep your own raw outputs local. The exact search path still uses scalar verification, and a faster approximate path is not a substitute for a certified decision bound.

## Energy-driven recombination

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/bench_energy.py --waves 8 > energy-8.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/bench_energy.py --waves 24 > energy-24.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/bench_energy.py --damage 0 > energy-stable.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/bench_energy.py --scale --size 30000 --dimension 384 --waves 2 > energy-30k.json
```

Quality experiment: same average-linkage reciprocal tree, same selected 20% leaf-position permutation, three seeds per dataset, fixed three-unit vs adaptive 16/32-unit frontier; eight or 24 waves, max 32 attempted regions per wave, up to two ancestor ascents for adaptive modes. Labels are evaluation-only. Global rebuild is the uncorrupted initial tree. The timing for local repair includes seed discovery, candidate rebuilds, scope decisions and publication verification; it excludes initial construction, artificial corruption and purity. Single timing per case, not repeated timing medians. Scale mode uses a balanced tree built from ordering random vectors by their first coordinate, without labels. Reports bounded wave throughput and energy reduction, not clustering quality or total convergence time. Pair counts are the number of unordered pair scores in local reciprocal merge waves, excluding seed rotation scoring and snapshot metadata work. They are not a count of all floating-point operations. Reference outputs are in [results/](../results/RESULTS.md); keep your own JSON outputs local.

### Paired incremental comparison

The earlier energy module ships unchanged in [`benchmarks/baseline/energy_v0.py`](baseline/README.md). `--paired` times it against the installed `treecryst.energy`, refuses to run if the baseline's Git blob hash differs from `d9a97450…`, and records the blob hash of both files in the output:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/bench_energy.py --paired --size 10000 --dimension 384 --waves 4 --repeats 3 > energy-paired-10000.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/bench_energy.py --paired --size 30000 --dimension 384 --waves 4 --repeats 3 > energy-paired-30000.json
```

Both implementations receive identical balanced synthetic starting trees and policy; setup is excluded. Each pair must produce identical children, accepted region counts and local pair counts or the benchmark fails. Reports include every wave's timing, actual seed rows scored, exposed rows recomputed and physical vector-page row copies. Sum per-wave medians for total and exclude wave 1 for warm timing. The first scan is unavoidable for a newly constructed tree. Neither the benchmark nor these optimizations change the repair objective or scope limits. No measured peak RSS or multicore claim.
