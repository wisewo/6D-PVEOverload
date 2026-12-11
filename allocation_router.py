"""One last allocation-aware router pilot: expert and margin as one action."""
import numpy as np
from model2_core import project, sums, MARGINS
from router_core import EXPERTS, RESOURCES, FEATURE_NAMES, fit_booster

WEIGHTS = (4, 9)
ACTIONS = [(m, g) for m in EXPERTS for g in MARGINS]
CONTEXT_NAMES = FEATURE_NAMES + ['cpu_budget','mem_budget','cpu_managed','mem_managed','task_count']


def context(x,d):
    return np.column_stack([x,d.capacity[d.group],sums(d.current,d.offsets)[d.group],
                            np.diff(np.r_[d.offsets,len(d.last)])[d.group]]).astype(np.float32)


def requests(p):
    return np.stack([p[i].max(1)*(1+g) for i in range(len(p)) for g in MARGINS])


def targets(req,d,keep):
    # Evaluate homogeneous actions under the existing projection. These are local
    # surrogate labels: actual mixed actions interact through the shared budget.
    result = np.empty((len(req),int(keep.sum()),2,2),np.float32)
    for i,a in enumerate(req):
        err = project(a,d)[keep,None,:]-d.y[keep]
        result[i,:,:,0] = np.maximum(-err,0).mean(1)
        result[i,:,:,1] = np.maximum(err,0).mean(1)
    return result


def train(x,y,rounds=100,threads=4,min_leaf=50,experts=EXPERTS,snapshots=None,save=None):
    import lightgbm as lgb
    n = len(x)
    if y.shape != (len(experts)*len(MARGINS),n,2,2) or not np.isfinite(y).all():
        raise ValueError('Invalid cost targets')
    a = np.column_stack([np.tile(x,(len(MARGINS),1)),np.repeat(MARGINS,n)]).astype(np.float32)
    params = dict(objective='regression',learning_rate=.05,num_leaves=31,min_data_in_leaf=min_leaf,
                  verbosity=-1,num_threads=threads,deterministic=True,force_col_wise=True,seed=20261209)
    models = {}
    for m,expert in enumerate(experts):
        sl = slice(m*len(MARGINS),(m+1)*len(MARGINS))
        for r,name in enumerate(RESOURCES):
            for k,metric in enumerate(('shortage','waste')):
                label = y[sl,:,r,k].reshape(-1)*1e4
                key = f'{expert}_{name}_{metric}'
                models[key] = fit_booster(key,params,lgb.Dataset(a,label=label,
                    feature_name=CONTEXT_NAMES+['margin']),rounds,snapshots,save)
    return models


def route(x,models,threads=4,experts=EXPERTS):
    n=len(x)
    risk=np.empty((len(experts)*len(MARGINS),n,2,2),np.float32)
    actions = [(e, margin) for e in experts for margin in MARGINS]
    for i,(expert,margin) in enumerate(actions):
        a=np.column_stack([x,np.full(n,margin,np.float32)])
        for r,name in enumerate(RESOURCES):
            for k,metric in enumerate(('shortage','waste')):
                risk[i,:,r,k]=models[f'{expert}_{name}_{metric}'].predict(a,num_threads=threads)
    if not np.isfinite(risk).all(): raise ValueError('Nonfinite action risk')
    risk=np.maximum(risk,0)
    return {w:(w*risk[:,:,:,0]+risk[:,:,:,1]).argmin(0) for w in WEIGHTS}


def selected_request(req,choices):
    n=req.shape[1]
    if choices.shape!=(n,2) or not np.issubdtype(choices.dtype,np.integer) or np.any((choices<0)|(choices>=len(req))):
        raise ValueError('Invalid actions')
    return np.column_stack([req[choices[:,r],np.arange(n),r] for r in range(2)])


def weighted_cost(score):
    return {str(w): {r:(w*z['shortage']+z['waste'])*score['observed_task_slots']/z['demand_sum']
            if z['demand_sum']>0 else None for r,z in score['metrics'].items()} for w in WEIGHTS}


def self_test():
    from types import SimpleNamespace
    n=96
    rng=np.random.default_rng(137)
    d=SimpleNamespace(last=np.arange(n),group=np.repeat(np.arange(n//2),2),offsets=np.arange(0,n,2),
                      capacity=np.full((n//2,2),.3),current=np.full((n,2),.05),
                      y=np.full((n,6,2),.1))
    x=context(rng.uniform(0,1,(n,28)),d)
    p=np.full((4,n,6,2),.1);p[0]=.05;p[1]=.2;p[3]=.12
    a=requests(p);keep=np.ones(n,bool);y=targets(a,d,keep)
    assert x.shape==(n,33) and a.shape==(16,n,2)
    assert np.allclose(y[8],0) and np.allclose(y[0,:,:,0],.05)
    c=np.full((n,2),8,dtype=int);assert np.allclose(selected_request(a,c),.1)
    models=train(x,y,rounds=3,threads=1,min_leaf=5)
    choices=route(x,models,threads=1)
    assert set(choices)==set(WEIGHTS) and len(models)==16
    for c in choices.values():
        z=project(selected_request(a,c),d)
        assert np.all(sums(z,d.offsets)<=d.capacity+1e-6)
    print('ALLOCATION_ROUTER_SYNTHETIC_PASS',flush=True)

if __name__=='__main__': self_test()
