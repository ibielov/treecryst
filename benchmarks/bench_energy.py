"""Bounded energy relaxation versus fixed three-unit repair and full rebuild."""
import argparse
import json
import hashlib
import importlib.util
import statistics
import sys
from pathlib import Path
import platform
from time import perf_counter
import numpy as np
import treecryst.energy
from treecryst.energy import EnergyTree, EnergyPolicy


def dataset(name,seed,n):
    rng=np.random.default_rng(seed)
    if name=='digits':
        from sklearn.datasets import load_digits
        x,y=load_digits(return_X_y=True); ids=rng.choice(len(x),n,replace=False)
        return x[ids],y[ids]
    y=np.arange(n)%16
    x=rng.normal(size=(16,384))[y]+(.6 if name=='separated' else 1.8)*rng.normal(size=(n,384))
    ids=rng.permutation(n)
    return x[ids],y[ids]


def purity(tree,labels):
    _,y=np.unique(labels,return_inverse=True); total=np.bincount(y)
    rows=np.zeros((2*len(y)-1,len(total)),dtype=np.int64)
    rows[np.arange(len(y)),y]=1
    value=0.
    for i in np.argsort(-tree.entry):
        if i>=tree.size:
            a,b=tree.children[i-tree.size]; rows[i]=rows[a]+rows[b]
            value+=float((rows[a]*rows[b])@(rows[i]/tree.count[i]))
    return value/int(np.sum(total*(total-1)//2))


def damage(tree,seed,fraction):
    rng=np.random.default_rng(seed+10000); ids=rng.choice(tree.size,int(tree.size*fraction),replace=False)
    perm=np.arange(tree.size); perm[ids]=rng.permutation(ids)
    ch=tree.children.copy(); mask=ch<tree.size; ch[mask]=perm[ch[mask]]
    return EnergyTree(tree.vectors,ch)


def run_local(tree,policy,waves,labels=None):
    start=perf_counter(); trace=[]; initial=tree.energy
    for _ in range(waves):
        r=tree.relax(policy); tree=r.tree
        trace.append(dict(regions=r.regions,tested=r.tested,pairs=r.pair_comparisons,frontier=r.max_frontier,gain=r.gain,net_gain=r.net_gain,ascents=r.ascents,seeds=r.seeds,rewired_edges=r.rewired_edges,moved_mass=r.moved_mass,seed_rows_scored=r.seed_rows_scored,updated_rows=r.updated_rows,copied_sum_rows=r.copied_sum_rows))
        if not r.regions: break
    result=dict(seconds=perf_counter()-start,energy=tree.energy,energy_drop=initial-tree.energy,
                regions=sum(r['regions'] for r in trace),pairs=sum(r['pairs'] for r in trace),
                max_frontier=max(r['frontier'] for r in trace),trace=trace)
    if labels is not None: result['purity']=purity(tree,labels)
    return result


def run(size=512,waves=8,damage_fraction=.2,seeds=(0,1,2)):
    cases=[]
    for name in ('separated','overlap','digits'):
        for seed in seeds:
            x,y=dataset(name,seed,size)
            start=perf_counter(); original=EnergyTree.build(x); rebuild=perf_counter()-start
            initial=damage(original,seed,damage_fraction)
            result=dict(dataset=name,seed=seed,size=size,initial_purity=purity(initial,y),initial_energy=initial.energy,
                        global_purity=purity(original,y),global_energy=original.energy,global_seconds=rebuild)
            for key,policy in [('fixed3',EnergyPolicy(max_frontier=3,max_ascents=0)),('adaptive16',EnergyPolicy(max_frontier=16,max_ascents=2)),('adaptive32',EnergyPolicy(max_frontier=32,max_ascents=2))]:
                result[key]=run_local(initial,policy,waves,y)
            cases.append(result)
            print(name,seed,[(k,round(result[k]['purity'],4),round(result[k]['seconds'],3)) for k in ('fixed3','adaptive16','adaptive32')],flush=True,file=__import__('sys').stderr)
    return dict(python=platform.python_version(),numpy=np.__version__,waves=waves,damage=damage_fraction,cases=cases)


def scale_fixture(size,dimension):
    rng=np.random.default_rng(42); x=rng.normal(size=(size,dimension)); active=np.argsort(x[:,0]); children=[]
    while len(active)>1:
        m=len(active)//2; children.extend(zip(active[:2*m:2],active[1:2*m:2])); active=np.r_[active[2*m:],np.arange(size+len(children)-m,size+len(children))]
    return x,np.asarray(children)


def scale(size,dimension=384,waves=2):
    x,children=scale_fixture(size,dimension)
    start=perf_counter(); t=EnergyTree(x,children); setup=perf_counter()-start
    return dict(size=size,dimension=dimension,setup_seconds=setup,initial_energy=t.energy,**run_local(t,EnergyPolicy(max_frontier=16,max_regions=32,max_ascents=2),waves))

BASELINE=Path(__file__).resolve().parent/'baseline'/'energy_v0.py'
BASELINE_BLOB='d9a974506bcf0ba968dbc1428d95af9d97511c90'


def git_blob(path):
    raw=Path(path).read_bytes()
    return hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()


def compare_scale(size,dimension,waves,repeats):
    """Paired comparison: shipped v0 energy module versus the installed treecryst.energy."""
    sha=git_blob(BASELINE)
    if sha!=BASELINE_BLOB:
        raise ValueError(f'{BASELINE} has been modified (blob {sha}, expected {BASELINE_BLOB})')
    spec=importlib.util.spec_from_file_location('_energy_v0',BASELINE)
    old=importlib.util.module_from_spec(spec); sys.modules[spec.name]=old
    spec.loader.exec_module(old)
    x,ch=scale_fixture(size,dimension); results=[]
    for rep in range(repeats):
        trees={'old':old.EnergyTree(x,ch),'new':EnergyTree(x,ch)}
        policies={k:cls(max_frontier=16,max_regions=32,max_ascents=2)
                  for k,cls in [('old',old.EnergyPolicy),('new',EnergyPolicy)]}
        trace=[]
        for _ in range(waves):
            timings={}; outcomes={}
            for key in (('old','new') if rep%2==0 else ('new','old')):
                start=perf_counter(); r=trees[key].relax(policies[key]); timings[key]=perf_counter()-start
                trees[key]=r.tree; outcomes[key]=r
            a,b=outcomes['old'],outcomes['new']
            if (not np.array_equal(a.tree.children,b.tree.children) or a.regions!=b.regions
                    or a.pair_comparisons!=b.pair_comparisons):
                raise AssertionError('paired hierarchy or work-count mismatch')
            trace.append(dict(**timings,regions=b.regions,pairs=b.pair_comparisons,
                scored=b.seed_rows_scored,updated=b.updated_rows,copied=b.copied_sum_rows))
        results.append(trace)
    medians={k:[statistics.median(r[w][k] for r in results) for w in range(waves)] for k in ('old','new')}
    return dict(size=size,dimension=dimension,waves=waves,repeats=repeats,baseline_blob=sha,
                candidate_blob=git_blob(treecryst.energy.__file__),
                python=platform.python_version(),numpy=np.__version__,repetitions=results,
                median_by_wave=medians,median_total={k:sum(v) for k,v in medians.items()},
                median_warm={k:sum(v[1:]) for k,v in medians.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--size',type=int,default=512); p.add_argument('--waves',type=int,default=8)
    p.add_argument('--damage',type=float,default=.2); p.add_argument('--scale',action='store_true')
    p.add_argument('--dimension',type=int,default=384); p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--paired',action='store_true',help='time the shipped v0 energy module against the current one')
    a=p.parse_args()
    if a.waves<1 or a.repeats<1: p.error('waves and repeats must be positive')
    if a.paired:
        result=compare_scale(a.size,a.dimension,a.waves,a.repeats)
    elif a.scale:
        result=scale(a.size,a.dimension,a.waves)
    else:
        result=run(a.size,a.waves,a.damage)
    print(json.dumps(result,indent=2))
