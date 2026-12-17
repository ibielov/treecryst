"""Paired full local repair and optional authors' GRINCH comparison."""
import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import platform
import statistics
import sys
import types
from pathlib import Path
from time import perf_counter

import numpy as np
from treecryst import Hierarchy

UPSTREAM = '80685bf636086744f0a922729f72b190deeebed9'
UPSTREAM_BLOB = '748974cfc045ea46dff0e0918f3555becf8b76e4'
MODES = [('scalar','scalar',True),('direct','direct',False),('gram','gram',False),('verified','direct',True)]


def dataset(name, seed, n):
    rng = np.random.default_rng(seed)
    if name == 'digits':
        from sklearn.datasets import load_digits
        x,y = load_digits(return_X_y=True)
        ids = rng.choice(len(x),n,replace=False)
        x,y = x[ids],y[ids]
    else:
        y = np.arange(n)%16
        x = rng.normal(size=(16,384))[y] + (.6 if name=='separated' else 1.8)*rng.normal(size=(n,384))
        ids = rng.permutation(n)
        x,y = x[ids],y[ids]
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-15),y


def purity(children,root,labels):
    """Exact dendrogram purity via same-label pairs at their least common ancestor."""
    _,y = np.unique(labels,return_inverse=True)
    total = np.bincount(y)
    denom = int(np.sum(total*(total-1)//2))
    if not denom:
        raise ValueError('need same-label pairs')
    stack,order,seen = [root],[],set()
    while stack:
        node=stack.pop()
        if node in seen:
            raise ValueError('not a tree')
        seen.add(node); order.append(node); stack.extend(children.get(node,()))
    counts,num,leaves = {},0.,set()
    for node in reversed(order):
        kids=children.get(node,())
        if kids:
            a=np.stack([counts.pop(c) for c in kids]); t=a.sum(axis=0)
            pairs=(t*t-(a*a).sum(axis=0))//2
            if t.sum():
                num+=float(pairs@(t/t.sum()))
        elif 0<=node<len(y):
            leaves.add(node); t=np.bincount([y[node]],minlength=len(total))
        else:
            t=np.zeros_like(total)
        counts[node]=t
    if leaves!=set(range(len(y))) or not np.array_equal(counts[root],total):
        raise ValueError('missing or duplicated observations')
    return num/denom


def quality(h,y,k):
    from sklearn.metrics import adjusted_rand_score
    n=len(y)
    def remap(i):
        return i-k-1 if i>k else n+i
    children={remap(i):[remap(c) for c in ch] for i,ch in enumerate(h.children) if ch}
    cost=sum(max(0.,h.cf.q[i]-h.cf.l[i]@h.cf.l[i]/h.cf.n[i]) for i in range(k+1) if h.cf.n[i])
    return dict(purity=purity(children,n,y),ari=adjusted_rand_score(y,h.parent[k+1:]),scatter=float(cost))


def initialize(x,seed,k,damage=.2):
    from sklearn.cluster import KMeans
    start=perf_counter()
    a=KMeans(n_clusters=k,n_init=1,max_iter=30,random_state=seed).fit_predict(x)
    rng=np.random.default_rng(seed+10000)
    ids=rng.choice(len(x),int(len(x)*damage),replace=False)
    a[ids]=rng.permutation(a[ids])
    h=Hierarchy.from_vectors([-1]+[0]*k+(a+1).tolist(),[True]*(k+1)+[False]*len(x),x,max_children=len(x))
    return h,perf_counter()-start


def shortlist(h,x,k):
    centers=h.cf.l[1:k+1]
    sim=x@(centers/np.maximum(np.linalg.norm(centers,axis=1,keepdims=True),1e-15)).T
    rows,owners=np.arange(len(x)),np.asarray(h.parent[k+1:])-1
    own=sim[rows,owners].copy(); sim[rows,owners]=-np.inf
    order=np.argsort(-sim,axis=1,kind='stable')[:,:2]
    chosen=np.argsort(-(sim[rows,order[:,0]]-own),kind='stable')[:4]
    ids=(chosen+k+1).tolist()
    return h.candidates(movers=ids,destinations={i:(order[j]+1).tolist() for i,j in zip(ids,chosen)})


def repair(initial,x,y,k,method,verify,rounds):
    h,trace,search,apply=initial,[],0.,0.
    start=perf_counter()
    for _ in range(rounds):
        begin=perf_counter()
        r=h.search(shortlist(h,x,k),method=method,verify=verify,max_evaluations=8192)
        search+=perf_counter()-begin
        if not r.complete:
            raise AssertionError('incomplete search')
        trace.append((r.evaluated,None if r.best is None else (r.best.kind,r.best.assignments),None if r.score is None else r.score.gain))
        if r.best is None:
            break
        begin=perf_counter(); h=h.apply(r.best); apply+=perf_counter()-begin
    seconds=perf_counter()-start
    return dict(seconds=seconds,search_seconds=search,apply_seconds=apply,evaluated=sum(t[0] for t in trace),moves=sum(t[1] is not None for t in trace),trace=trace,parents=h.parent,**quality(h,y,k))


def ward(x,y,k):
    from scipy.cluster.hierarchy import linkage,cut_tree
    from sklearn.metrics import adjusted_rand_score
    start=perf_counter(); z=linkage(x,method='ward'); seconds=perf_counter()-start
    n=len(x)
    return dict(seconds=seconds,purity=purity({n+i:[int(a),int(b)] for i,(a,b,_,_) in enumerate(z)},2*n-2,y),ari=adjusted_rand_score(y,cut_tree(z,n_clusters=k).ravel()))


def upstream(x,y,source):
    """Authors' exact Python source, verified against the pinned Git blob."""
    source=Path(source).resolve()
    raw=source.read_bytes()
    sha=hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()
    if sha!=UPSTREAM_BLOB:
        raise ValueError('requires upstream grinch_alg.py blob '+UPSTREAM_BLOB)
    # NumPy 2 removed np.Inf; the alias is semantically identical. The
    # pinned module imports wandb but every use is commented out. Stub only
    # this unused import when unavailable, not any numerical operation.
    alias=not hasattr(np,'Inf')
    stub=importlib.util.find_spec('wandb') is None
    if alias:
        np.Inf=np.inf
    if stub:
        sys.modules['wandb']=types.ModuleType('wandb')
    try:
        os.environ['WANDB_MODE']='disabled'
        spec=importlib.util.spec_from_file_location('_benchmark_upstream_grinch',source)
        module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        with open(os.devnull,'w') as sink, contextlib.redirect_stderr(sink):
            start=perf_counter(); g=module.Grinch(points=x.astype(np.float32),max_num_points=len(x)+1,norm='l2',sim='dot')
            g.build_dendrogram(); seconds=perf_counter()-start
        children,todo,seen={},[int(g.root())],set()
        while todo:
            node=todo.pop()
            if node in seen:
                raise ValueError('not a tree')
            seen.add(node); ch=[int(c) for c in g.get_children(node)]
            if ch:
                children[node]=ch; todo.extend(ch)
        return dict(seconds=seconds,purity=purity(children,int(g.root()),y),commit=UPSTREAM,blob=sha,norm='l2',sim='dot',rotate_cap=100,graft_cap=100,numpy_inf_alias=alias,unused_wandb_stub=stub)
    finally:
        if alias:
            del np.Inf
        if stub:
            sys.modules.pop('wandb',None)


def run(names,seeds,n,k,rounds,repeats,source=None,damage=.2,checkpoint=None):
    if not 3 <= k <= n or n < 16 or rounds < 1 or repeats < 1 or not 0 <= damage <= 1:
        raise ValueError('invalid benchmark dimensions, rounds, repeats or damage')
    from threadpoolctl import threadpool_limits,threadpool_info
    import sklearn
    import scipy
    cases=[]
    with threadpool_limits(limits=1):
        for name in names:
            for seed in seeds:
                x,y=dataset(name,seed,n); h,setup=initialize(x,seed,k,damage)
                measurements={m:[] for m,_,_ in MODES}
                for i in range(repeats):
                    for m,method,verify in MODES[i%len(MODES):]+MODES[:i%len(MODES)]:
                        measurements[m].append(repair(h,x,y,k,method,verify,rounds))
                ref=measurements['scalar'][0]
                modes={m:dict(v[0],seconds=statistics.median(r['seconds'] for r in v),search_seconds=statistics.median(r['search_seconds'] for r in v),apply_seconds=statistics.median(r['apply_seconds'] for r in v),samples=[r['seconds'] for r in v],trace_match=all(r['trace']==ref['trace'] for r in v),hierarchy_match=all(r['parents']==ref['parents'] for r in v)) for m,v in measurements.items()}
                c=dict(dataset=name,seed=seed,size=n,dimension=x.shape[1],groups=k,init_seconds=setup,initial=quality(h,y,k),modes=modes,ward=ward(x,y,k))
                if source:
                    u=[upstream(x,y,source) for _ in range(repeats)]
                    c['upstream']=dict(u[0],seconds=statistics.median(r['seconds'] for r in u),samples=[r['seconds'] for r in u],purities=[r['purity'] for r in u])
                cases.append(c)
                if checkpoint:
                    with Path(checkpoint).open('a',encoding='utf-8') as f:
                        f.write(json.dumps(dict(damage=damage,rounds=rounds,repeats=repeats,case=c))+'\n')
                print(name,seed,{m:round(v['seconds'],4) for m,v in modes.items()},file=sys.stderr,flush=True)
        return dict(python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__,scipy=scipy.__version__,platform=platform.platform(),pools=threadpool_info(),rounds=rounds,repeats=repeats,damage=damage,cases=cases)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--datasets',nargs='+',default=['separated','overlap','digits'],choices=['separated','overlap','digits'])
    p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    p.add_argument('--size',type=int,default=512)
    p.add_argument('--groups',type=int,default=16)
    p.add_argument('--rounds',type=int,default=3)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--damage',type=float,default=.2)
    p.add_argument('--upstream-source',help='path to grinch_alg.py at pinned iesl/grinch commit '+UPSTREAM)
    p.add_argument('--checkpoint',help='append each completed case to this JSONL file')
    a=p.parse_args()
    print(json.dumps(run(a.datasets,a.seeds,a.size,a.groups,a.rounds,a.repeats,a.upstream_source,a.damage,a.checkpoint),indent=2))
