"""Compare identical local candidate plans, not different clustering quality."""
import argparse
import json
import platform
import statistics
from time import perf_counter

import numpy as np
from treecryst import Hierarchy, Move, score_projections


def run(count=2048, dimension=384, groups=32, members=16, repeats=3):
    rng = np.random.default_rng(42)
    vectors = rng.normal(size=(groups*members, dimension))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    start = perf_counter()
    tree = Hierarchy.from_vectors([-1]+[0]*groups+
        np.repeat(np.arange(1, groups+1), members).tolist(),
        [True]*(groups+1)+[False]*len(vectors), vectors, max_children=max(groups, members+1))
    plans = []
    for i in range(count):
        a, b = rng.choice(groups, 2, replace=False)
        x = groups+1+a*members+int(rng.integers(members))
        y = groups+1+b*members+int(rng.integers(members))
        move = Move('exchange', ((x, b+1), (y, a+1))) if i%2 else Move('graft', ((x, b+1),))
        plan = tree.plan(move)
        if plan is None:
            raise AssertionError('invalid benchmark fixture')
        plans.append(plan)
    setup = perf_counter()-start
    baseline = score_projections(tree.cf, plans, method='scalar')
    results = {}
    for method, verify in [('scalar', True), ('direct', False), ('gram', False), ('direct', True)]:
        samples = []
        for _ in range(repeats):
            start = perf_counter()
            scores = score_projections(tree.cf, plans, method=method, verify=verify)
            samples.append(perf_counter()-start)
        gains = np.array([s.gain for s in scores]); reference = np.array([s.gain for s in baseline])
        valid = np.array([s.eligible for s in scores]); expected = np.array([s.eligible for s in baseline])
        threshold = 1e-8
        results[f'{method}-{ "verified" if verify else "fast" }'] = dict(
            seconds=statistics.median(samples), samples=samples,
            max_abs_gain_error=float(np.max(np.abs(gains-reference))),
            eligibility_mismatches=int(np.count_nonzero(valid != expected)),
            acceptance_mismatches=int(np.count_nonzero((valid & (gains>threshold)) != (expected & (reference>threshold)))))
    return dict(python=platform.python_version(), numpy=np.__version__, candidates=count,
                dimension=dimension, groups=groups, members=members, setup_seconds=setup, results=results)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--count', type=int, default=2048)
    p.add_argument('--dimension', type=int, default=384)
    p.add_argument('--repeats', type=int, default=3)
    args = p.parse_args()
    print(json.dumps(run(count=args.count, dimension=args.dimension, repeats=args.repeats), indent=2))
