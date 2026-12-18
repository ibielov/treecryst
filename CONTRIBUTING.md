# Contributing

Thanks for your interest in `treecryst`. This is a small, focused library; contributions that keep it that way are welcome.

## Development setup

```sh
git clone https://github.com/ibielov/treecryst
cd treecryst
pip install -e .[bench]
```

The `bench` extra pulls in scikit-learn, SciPy and the other packages needed only for the benchmarks. The library itself depends on NumPy alone.

## Running tests

```sh
python -m unittest test_scatter test_energy test_frontier -v
python -m unittest discover -s benchmarks -p test_bench_repair.py -v
```

Tests live at the repository root and import the installed `treecryst` package. CI runs them on Python 3.10–3.13.

## Code style

- **NumPy-only core.** The `treecryst` package must not import anything beyond the Python standard library and NumPy. Stores, schedulers, embedders and other integrations belong in adapters outside the package.
- **Verify before publishing.** Any change that alters a tree must be checked against an independent recomputation before it is returned, and must leave the input snapshot unchanged.
- **Determinism.** Same input and policy must produce the same tree. Use explicit tie-breaking; do not rely on hash or set iteration order for algorithmic choices. No randomness without an explicit seed.
- **Bounded work.** New search paths need explicit limits (frontier size, regions, evaluations, scratch bytes) and must report when a budget was exhausted.
- Prefer clear vectorized NumPy over clever tricks; comment where the vectorization is not obvious.

## Running benchmarks

Start with `benchmarks/REPRODUCING.md`: it has the exact commands for every table in `results/RESULTS.md`. Pin BLAS threads (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`) before importing NumPy. Keep your own outputs outside the repository unless they replace a published reference run.

- `bench_energy.py`: energy repair quality, scale, and `--paired` comparison against `benchmarks/baseline/energy_v0.py`. Do not edit the baseline file; the benchmark checks its hash.
- `bench_scoring.py`: batched direct/Gram scoring against the scalar reference.
- `bench_repair.py`: scatter repair, optionally against the authors' GRINCH at a pinned commit.

## Pull requests

- Include tests for any behavior change.
- Run the full test suite before submitting.
- Keep changes focused: one logical change per PR.
- Update `CHANGELOG.md` under `[Unreleased]` for user-visible changes.
