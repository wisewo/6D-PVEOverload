"""Causal, resource-wise hard routing among four frozen forecasters."""
import numpy as np

EXPERTS = ('persistence', 'moving_average', 'lstm', 'transformer')
RESOURCES = ('cpu', 'mem')
FIELDS = ('level', 'last', 'std', 'variation', 'trend', 'signed_trend', 'range',
          'relative_std', 'recent_change', 'lag1', 'lag6', 'lag12', 'peak_fraction', 'zero_fraction')
FEATURE_NAMES = [f'{r}_{f}' for r in RESOURCES for f in FIELDS]
RULES = ('level', 'variation', 'trend', 'range')
ROUTERS = tuple('rule-'+f for f in RULES) + ('classification', 'regression')
POLICIES = EXPERTS + ('fixed-day4',) + ROUTERS + ('oracle-mae',)


def profile(x):
    """x: [sample,24,2], physical ratios from the past only."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3 or x.shape[1:] != (24,2) or not np.isfinite(x).all():
        raise ValueError('Invalid causal history')
    out = []
    for r in range(2):
        z = x[:,:,r]
        level = z.mean(1)
        std = z.std(1)
        signed = z[:,-1]-z[:,0]
        def acf(lag):
            a,b = z[:,:-lag],z[:,lag:]
            a,b = a-a.mean(1,keepdims=True),b-b.mean(1,keepdims=True)
            den = np.sqrt((a*a).sum(1)*(b*b).sum(1))
            return np.divide((a*b).sum(1),den,out=np.zeros(len(z)),where=den>1e-20)
        out.extend([level,z[:,-1],std,np.abs(np.diff(z,axis=1)).mean(1),np.abs(signed),signed,
                    np.ptp(z,axis=1),std/np.maximum(level,1e-6),z[:,-6:].mean(1)-z[:,:-6].mean(1),
                    acf(1),acf(6),acf(12),(z>level[:,None]+2*std[:,None]).mean(1),(z<=1e-8).mean(1)])
    return np.column_stack(out).astype(np.float32)


def losses(p,y):
    """p [expert,sample,6,2], y [sample,6,2]; returns [sample,2,expert]."""
    if p.ndim != 4 or len(p) < 1 or p.shape[1:] != (len(y),6,2) or y.shape[1:] != (6,2) or not np.isfinite(p).all() or not np.isfinite(y).all():
        raise ValueError('Expected complete six-step labels and forecasts')
    return np.abs(p.astype(np.float64)-y[None]).mean(2).transpose(1,2,0)


def choose(p,c):
    c = np.asarray(c)
    n = p.shape[1]
    if c.shape != (n,2) or not np.issubdtype(c.dtype,np.integer) or np.any((c<0)|(c>=len(p))):
        raise ValueError('Invalid expert choices')
    result = np.empty((n,6,2), dtype=p.dtype)
    for r in range(2):
        result[:,:,r] = p[c[:,r],np.arange(n),:,r]
    return result


def fit_rules(x,cost):
    fixed = cost.mean(0).argmin(1)
    rules = {}
    for f in RULES:
        rows = []
        for r in range(2):
            v = x[:,r*len(FIELDS)+FIELDS.index(f)]
            edges = np.quantile(v,[.25,.5,.75])
            b = np.searchsorted(edges,v,side='right')
            choices = [int(cost[b==i,r].mean(0).argmin()) if (b==i).any() else int(fixed[r]) for i in range(4)]
            rows.append(dict(edges=edges.tolist(),choices=choices))
        rules[f] = rows
    return fixed.tolist(),rules


def apply_rules(x,rules):
    result = {}
    for f,rows in rules.items():
        cols = []
        for r,row in enumerate(rows):
            v = x[:,r*len(FIELDS)+FIELDS.index(f)]
            cols.append(np.asarray(row['choices'])[np.searchsorted(row['edges'],v,side='right')])
        result['rule-'+f] = np.column_stack(cols)
    return result


def fit_booster(key, params, dataset, rounds, snapshots=None, save=None):
    import lightgbm as lgb
    if snapshots is not None and key in snapshots:
        return lgb.Booster(model_str=snapshots[key])
    booster = lgb.train(params,dataset,num_boost_round=rounds)
    if save is not None:
        snapshots[key] = booster.model_to_string()
        save(snapshots)
    return booster


def train(x,cost,rounds=100,threads=4,min_leaf=50,experts=EXPERTS,snapshots=None,save=None):
    """Both learned routers use exactly the same past-only features, labels and fit budget per booster."""
    import lightgbm as lgb
    params = dict(learning_rate=.05,num_leaves=31,min_data_in_leaf=min_leaf,verbosity=-1,
                  num_threads=threads,deterministic=True,force_col_wise=True,seed=20261209)
    if cost.shape != (len(x),2,len(experts)) or len(set(experts)) != len(experts):
        raise ValueError('Router cost and expert axis differ')
    models = {}
    for r,name in enumerate(RESOURCES):
        label = cost[:,r].argmin(1)
        models['cls_'+name] = fit_booster('cls_'+name,dict(params,objective='multiclass',num_class=len(experts)),
                            lgb.Dataset(x,label=label,feature_name=FEATURE_NAMES),rounds,snapshots,save)
        # Regress expected absolute error in 1e-4 server-capacity units for numerical scaling.
        for m,e in enumerate(experts):
            models['reg_'+name+'_'+e] = fit_booster('reg_'+name+'_'+e,dict(params,objective='regression'),
                            lgb.Dataset(x,label=cost[:,r,m]*1e4,feature_name=FEATURE_NAMES),rounds,snapshots,save)
    return models


def route(x,models,threads=4,experts=EXPERTS):
    cls,reg = [],[]
    for name in RESOURCES:
        prob = models['cls_'+name].predict(x,num_threads=threads)
        risk = np.column_stack([models['reg_'+name+'_'+e].predict(x,num_threads=threads) for e in experts])
        if not np.isfinite(prob).all() or not np.isfinite(risk).all():
            raise ValueError('Nonfinite router output')
        cls.append(prob.argmax(1))
        reg.append(np.maximum(risk,0).argmin(1))
    return {'classification':np.column_stack(cls),'regression':np.column_stack(reg)}


def score(p,c,y,keep,cost,experts=EXPERTS):
    """Score only complete horizons; selection rates describe the full decision cohort."""
    chosen = choose(p,c)[keep].astype(np.float64)
    e = chosen-y[keep]
    result = {}
    for r,name in enumerate(RESOURCES):
        realized = cost[np.arange(len(cost)),r,c[keep,r]]
        regret = np.maximum(0,realized-cost[:,r].min(1))
        result[name] = dict(mae=float(np.abs(e[:,:,r]).mean()),rmse=float(np.sqrt(np.square(e[:,:,r]).mean())),
              mean_regret=float(regret.mean()),oracle_match=float((regret<=1e-10).mean()),
              selection_counts=np.bincount(c[:,r],minlength=len(experts)).tolist())
    # Both resources may select the same neural expert; count needed task-level calls once.
    result['neural_task_calls'] = {m:int((c==i).any(1).sum()) for i,m in enumerate(experts) if m not in ('persistence','moving_average','lightgbm')}
    return result


def self_test():
    rng = np.random.default_rng(137)
    x = rng.uniform(0,.1,(128,24,2)).astype(np.float32)
    x[0] = 0
    f = profile(x)
    assert f.shape == (128,28) and np.isfinite(f).all() and np.array_equal(f[0],np.array(([0]*13+[1])*2))
    y = rng.uniform(0,.1,(128,6,2))
    p = np.repeat(y[None],4,axis=0)+.02
    winner = rng.integers(0,4,(128,2))
    for r in range(2): p[winner[:,r],np.arange(128),:,r] = y[:,:,r]
    c = losses(p,y)
    assert np.array_equal(c.argmin(2),winner)
    assert np.allclose(choose(p,winner),y)
    fixed,rules = fit_rules(f,c)
    selections = apply_rules(f,rules)
    models = train(f,c,rounds=3,threads=1,min_leaf=5)
    selections.update(route(f,models,threads=1))
    assert set(selections)==set(ROUTERS)
    for a in selections.values():
        s = score(p,a,y,np.ones(len(y),bool),c)
        assert all(sum(s[r]['selection_counts'])==128 for r in RESOURCES)
    s = score(p,winner,y,np.ones(len(y),bool),c)
    assert s['cpu']['mae']==s['mem']['mae']==0 and s['cpu']['oracle_match']==1
    print('ROUTER_SYNTHETIC_PASS',flush=True)

if __name__=='__main__': self_test()
