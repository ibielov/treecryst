# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-17

### Added

- Energy engine (`EnergyTree`, `EnergyPolicy`): binary hierarchy construction by reciprocal-nearest-neighbor agglomeration, and bounded relaxation waves under Dasgupta's cost with shifted-cosine similarity. Rotation-gain seeds, adaptive frontiers that grow only while the measured marginal net gain improves, change/mass/expansion penalties, verified copy-on-write publication.
- Incremental relaxation: dirty-root seed rescoring and page-wise copy-on-write CF/energy publication, with full-rebuild equivalence tests. Counters `seed_rows_scored`, `updated_rows`, `copied_sum_rows`.
- Bounded sibling-cut API for non-binary CF hierarchies (`Unit`, `CutPolicy`, `evaluate_cut`, `recombine`; see `INTEGRATION.md`).
- Reference scatter API: raw `CFTable`, sparse direct and tiled Gram scoring with a scalar `math.fsum` reference; graft, exchange and rotation planning; deterministic bounded search; copy-on-apply. Exact mode is the default; fast mode is opt-in.
- Benchmarks and reference results (`benchmarks/`, `results/`): energy repair quality and scale, paired comparison against the shipped v0 energy module (`benchmarks/baseline/`), batched scoring, scatter repair, and a pinned comparison against the authors' GRINCH.
- Prior-art and attribution section (Dasgupta's cost, PERCH, GRINCH, BIRCH cluster features, reciprocal-nearest-neighbor agglomeration).

[Unreleased]: https://github.com/ibielov/treecryst/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/ibielov/treecryst/releases/tag/v0.1.0
