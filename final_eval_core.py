"""Frozen evaluation utilities. No training or label-dependent policy selection."""
import numpy as np
from model2_core import project, sums, MARGINS
from router_core import EXPERTS, RESOURCES
from allocation_router import ACTIONS, CONTEXT_NAMES

def action_risks(x, models, threads=4):
    risk=np.empty((len(ACTIONS),len(x),2,2),np.float32)
    for i,(expert,margin) in enumerate(ACTIONS):
        a=np.column_stack([x,np.full(len(x),margin,np.float32)])
        for r,name in enumerate(RESOURCES):
            for k,metric in enumerate(('shortage','waste')):
                risk[i,:,r,k]=models[f'{expert}_{name}_{metric}'].predict(a,num_threads=threads)
    if not np.isfinite(risk).all():
        raise ValueError('Nonfinite action risks')
    return np.maximum(risk,0)

def choices(risk,weight,fixed_actions):
    """Constrained minimization of the identical risk model in all four cells."""
    n=risk.shape[1]
    z=weight*risk[...,0]+risk[...,1]
    out={}
    for name,fix_e,fix_g in [('A-fixed',True,True),('B-margin-only',True,False),
                             ('C-expert-only',False,True),('D-full',False,False)]:
        c=np.empty((n,2),np.int64)
        for r,action in enumerate(fixed_actions):
            permitted=np.array([i for i in range(len(ACTIONS))
                if (not fix_e or i//len(MARGINS)==action//len(MARGINS))
                and (not fix_g or i%len(MARGINS)==action%len(MARGINS))])
            c[:,r]=permitted[z[permitted,:,r].argmin(0)]
        out[name]=c
    return out

def match_budget(request,reference,d):
    """Same actual allocation sum for every server/decision/resource.
    Proportional scaling may increase OR decrease allocation; all-zero request
    gets an equal split, with no future-demand information. This is a controlled
    redistribution experiment, not a new production policy.
    """
    a=np.maximum(np.asarray(request,dtype=np.float64),0)
    b=np.asarray(reference,dtype=np.float64)
    if a.shape!=d.current.shape or b.shape!=a.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Invalid budget-matching inputs')
    target=sums(b,d.offsets)
    total=sums(a,d.offsets)
    size=np.diff(np.r_[d.offsets,len(a)])
    scale=np.divide(target,total,out=np.zeros_like(target),where=total>0)
    result=a*scale[d.group]
    zero=(total==0)[d.group]
    result=np.where(zero,(target/size[:,None])[d.group],result)
    if not np.allclose(sums(result,d.offsets),target,rtol=1e-9,atol=1e-10):
        raise RuntimeError('Equal budget invariant violated')
    if (result<0).any() or (target>d.capacity+1e-6).any():
        raise RuntimeError('Capacity invariant violated')
    return result

def per_server(a,d,task_server):
    """Sufficient statistics; preserve all decisions and slots of each server."""
    ids=task_server[d.task].astype(np.int64)
    servers,idx=np.unique(ids,return_inverse=True)
    group_ids=idx[d.offsets]
    if not np.array_equal(group_ids[d.group],idx):
        raise ValueError('Group/server mapping mismatch')
    def sum_task(x):
        return np.column_stack([np.bincount(idx,weights=x[:,r],minlength=len(servers)) for r in range(2)])
    error=a[:,None,:]-d.y
    count=np.bincount(idx,weights=d.observed.sum(1),minlength=len(servers))
    total=sums(a,d.offsets)
    over=np.maximum(total[:,None,:]-d.future_capacity,0)
    return dict(server_ids=servers.tolist(),slots=count.tolist(),
        demand=sum_task(np.nansum(d.y,axis=1)).tolist(),
        shortage=sum_task(np.nansum(np.maximum(-error,0),axis=1)).tolist(),
        waste=sum_task(np.nansum(np.maximum(error,0),axis=1)).tolist(),
        shortage_count=sum_task((error< -1e-6).sum(1)).tolist(),
        allocated=sum_task(a).tolist(),
        future_overbook=np.column_stack([np.bincount(group_ids,weights=np.nansum(over[:,:,r],axis=1),
                                                    minlength=len(servers)) for r in range(2)]).tolist())

def paired_bootstrap(candidate,baseline,draws=10000,seed=20261209):
    """Cluster bootstrap over server IDs, paired and weighted by observed slots/demand."""
    if any(candidate[k]!=baseline[k] for k in ('server_ids','slots','demand')):
        raise ValueError('Unpaired server cohorts')
    n=len(candidate['server_ids'])
    if n<2:
        raise ValueError('Need at least two servers')
    rng=np.random.default_rng(seed)
    # Multinomial counts are exactly sampling n servers with replacement.
    counts=rng.multinomial(n,np.full(n,1/n),size=draws)
    s=np.asarray(candidate['slots'],float)
    d=np.asarray(candidate['demand'],float)
    out={}
    for r,name in enumerate(RESOURCES):
        out[name]={}
        for metric in ('shortage','waste','shortage_rate','cost9','cost4'):
            if metric.startswith('cost'):
                w=int(metric[4:])
                def num(z):return w*np.asarray(z['shortage'])[:,r]+np.asarray(z['waste'])[:,r]
                den=d[:,r]
            else:
                key='shortage_count' if metric=='shortage_rate' else metric
                def num(z):return np.asarray(z[key])[:,r]
                den=s
            delta=num(candidate)-num(baseline)
            base=num(baseline)
            denominator=counts@den
            valid=denominator>0
            dif=(counts@delta)[valid]/denominator[valid]
            baseline_draw=(counts@base)[valid]
            rel=baseline_draw>0
            relative=-100*(counts@delta)[valid][rel]/baseline_draw[rel]
            def interval(x):
                return np.quantile(x,[.025,.975]).tolist() if len(x) else None
            out[name][metric]=dict(delta=float(delta.sum()/den.sum()) if den.sum()>0 else None,
                delta_ci95=interval(dif),relative_reduction_percent=float(-100*delta.sum()/base.sum()) if base.sum()>0 else None,
                relative_reduction_ci95=interval(relative),valid_draws=int(valid.sum()),relative_valid_draws=int(rel.sum()))
    return dict(n_servers=n,draws=draws,seed=seed,direction='candidate minus baseline (negative is better)',metrics=out)

def self_test():
    from types import SimpleNamespace
    d=SimpleNamespace(current=np.zeros((4,2)),offsets=np.array([0,2]),group=np.array([0,0,1,1]),
        capacity=np.array([[.4,.4],[.3,.3]]),task=np.arange(4),
        y=np.full((4,6,2),.1),observed=np.ones((4,6),bool),future_capacity=np.full((2,6,2),.4))
    b=np.array([[.1,.1],[.2,.2],[.05,.05],[.1,.1]])
    a=match_budget(np.array([[0,2],[0,1],[1,0],[3,0]]),b,d)
    assert np.allclose(sums(a,d.offsets),sums(b,d.offsets))
    risk=np.ones((16,4,2,2),np.float32);risk[15]=0
    c=choices(risk,9,[0,5])
    assert np.all(c['D-full']==15) and np.all(c['A-fixed']==[0,5])
    assert np.all(c['B-margin-only'][:,0]//4==0) and np.all(c['C-expert-only'][:,1]%4==1)
    x=per_server(a,d,np.array([0,0,1,1]))
    ci=paired_bootstrap(x,x,draws=100)
    assert ci['metrics']['cpu']['shortage']['delta_ci95']==[0.,0.]
    print('FINAL_EVAL_SYNTHETIC_PASS',flush=True)
