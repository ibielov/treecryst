# Benchmark baseline

`energy_v0.py` is the library's energy engine before incremental seed scoring and copy-on-write publication were added. It is kept byte-for-byte unchanged so the paired benchmark (`bench_energy.py --paired`) can show the newer engine builds identical trees, and how much faster it is.

- Git blob hash: `d9a974506bcf0ba968dbc1428d95af9d97511c90`. The benchmark checks it and refuses a modified file.
- Depends only on NumPy. It is not part of the installed package and is not a supported API.
- Same license as the rest of the repository.

Don't edit this file. To compare against a different baseline, add a new file instead.
