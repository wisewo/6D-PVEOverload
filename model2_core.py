"""Model 2 pilot: causal decision cohorts, capacity projection, replay metrics."""
from dataclasses import dataclass
import numpy as np

H, F, DAY, NWIN = 24, 6, 288, 1728
COLS = (0, 2)
MARGINS = (0.0, 0.1, 0.25, 0.5)
ALPHA = 0.9
EPS = 1e-6


@dataclass
class Decisions:
    last: np.ndarray
    task: np.ndarray
    t: np.ndarray
    group: np.ndarray
    offsets: np.ndarray
    current: np.ndarray
    capacity: np.ndarray
    y: np.ndarray
    observed: np.ndarray
    future_capacity: np.ndarray
    audit: dict


def sums(x, offsets):
    return np.add.reduceat(x, offsets, axis=0)


def decisions(values, task, segment, window, real, task_server, server, usable, day, *, allow_final=False):
    """Day 3/4 (0-based); day 5 requires explicit final-evaluation opt-in. Causal membership/capacity."""
    if day not in (3, 4) and not (allow_final and day == 5):
        raise ValueError('Pilot only supports m2_train and val')
    parts = []
    for lo in range(H-1, len(window), 500_000):
        i = np.arange(lo, min(lo+500_000, len(window)))
        j = i-H+1
        t = window[i]+1
        ok = (task[i]==task[j]) & (segment[i]==segment[j]) & (window[i]-window[j]==H-1)
        ok &= real[i] & (t//DAY==day) & (t%F==0) & (t<=NWIN-F)
        parts.append(i[ok])
    last = np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
    if not len(last):
        raise ValueError('No history-qualified tasks')
    t = window[last]+1
    sid = task_server[task[last]]
    g = sid.astype(np.int64)*NWIN+t
    order = np.lexsort((task[last],g))
    last, g = last[order], g[order]
    group, offsets = np.unique(g,return_index=True)
    gs, gt = group//NWIN, group%NWIN
    size = np.diff(np.r_[offsets,len(last)])
    current = values[last][:,COLS].astype(np.float64)
    demand = sums(current,offsets)
    total = server[gs,gt-1,:2]
    # Reserve observed usage of ALL work outside the managed cohort, not just background.
    valid = usable[gs,gt-1] & np.isfinite(total).all(1) & (demand<=total+EPS).all(1)
    audit = dict(history_groups=len(group), history_tasks=len(last),
                 excluded_current_audit=int((~usable[gs,gt-1]).sum()),
                 excluded_current_inconsistent=int((usable[gs,gt-1]&~valid).sum()))
    keep = np.repeat(valid,size)
    last,g,current = last[keep],g[keep],current[keep]
    if not len(last):
        raise ValueError('No decisions with audited current capacity')
    group, offsets = np.unique(g,return_index=True)
    gs,gt = group//NWIN,group%NWIN
    size = np.diff(np.r_[offsets,len(last)])
    gi = np.repeat(np.arange(len(group)),size)
    current_total = server[gs,gt-1,:2]
    residual = np.maximum(0,current_total-sums(current,offsets))
    cap = np.clip(np.minimum(1-residual,server[gs,gt-1,4:6]),0,1)
    tid,t = task[last],window[last]+1
    # ONLY after membership is fixed: exact future observation lookup (no zero fill).
    keys = task.astype(np.int64)*NWIN+window
    if np.any(keys[1:]<=keys[:-1]):
        raise ValueError('Task/window index not strictly ordered')
    q = tid.astype(np.int64)[:,None]*NWIN+t[:,None]+np.arange(F)
    pos = np.searchsorted(keys,q)
    pos = np.minimum(pos,len(keys)-1)
    obs = (keys[pos]==q)&real[pos]
    y = values[pos][:,:,COLS].astype(np.float64)
    y[~obs] = np.nan
    # Ex-post audit only, never fed to policies. All managed task labels required.
    all_obs = sums(obs.astype(np.int32),offsets)==size[:,None]
    future_idx = gt[:,None]+np.arange(F)
    total_future = server[gs[:,None],future_idx,:2]
    managed = sums(np.nan_to_num(y,nan=0),offsets)
    ok = all_obs & usable[gs[:,None],future_idx] & (managed<=total_future+EPS).all(-1)
    fcap = np.clip(np.minimum(1-np.maximum(0,total_future-managed),
                             server[gs[:,None],future_idx,4:6]),0,1)
    fcap[~ok] = np.nan
    audit.update(decision_groups=len(group),decision_tasks=len(last),
                 potential_server_decisions=int(len(server)*DAY//F),
                 observed_task_slots=int(obs.sum()),total_task_slots=int(obs.size),
                 audited_future_server_slots=int(ok.sum()),total_future_server_slots=int(ok.size))
    return Decisions(last,tid,t,gi,offsets,current,cap,y,obs,fcap,audit)


def project(request,d):
    """Nonnegative proportional allocation under each current server budget."""
    a=np.asarray(request,dtype=np.float64)
    if a.shape!=d.current.shape or not np.isfinite(a).all():
        raise ValueError('Invalid request shape or values')
    a=np.maximum(a,0)
    total=sums(a,d.offsets)
    scale=np.minimum(1,np.divide(d.capacity,total,out=np.ones_like(total),where=total>0))
    result=a*scale[d.group]
    if np.any(sums(result,d.offsets)>d.capacity+EPS):
        raise RuntimeError('Capacity projection failed')
    return result


def features(history_summary,pred,d):
    size=np.diff(np.r_[d.offsets,len(d.last)])
    return np.column_stack([history_summary,pred.reshape(len(d.last),-1),
                            d.capacity[d.group],sums(d.current,d.offsets)[d.group],
                            size[d.group]]).astype(np.float32)


def fit_quantiles(x,d,threads=4):
    import lightgbm as lgb
    i,h=np.nonzero(d.observed)
    if not len(i):
        raise ValueError('No observed training labels')
    a=x[i]
    models=[]
    for r in range(2):
        train=lgb.Dataset(a,label=d.y[i,h,r].astype(np.float32))
        models.append(lgb.train(dict(objective='quantile',alpha=ALPHA,learning_rate=0.05,
                                     num_leaves=31,min_data_in_leaf=50,verbosity=-1,
                                     num_threads=threads,deterministic=True,force_col_wise=True,
                                     seed=20261209),train,num_boost_round=100))
    return models


def evaluate(a,d):
    """Observed demand is a proxy; task slots and audited server slots have separate masks."""
    error=a[:,None,:]-d.y
    count=int(d.observed.sum())
    if not count:
        raise ValueError('No observed validation labels')
    shortage=np.maximum(-error,0); waste=np.maximum(error,0)
    total=sums(a,d.offsets)
    fover=np.maximum(total[:,None,:]-d.future_capacity,0)
    fcount=int(np.isfinite(d.future_capacity[:,:,0]).sum())
    order=np.lexsort((d.t,d.task))
    before,after=order[:-1],order[1:]
    pair=(d.task[before]==d.task[after])&(d.t[after]-d.t[before]==F)
    delta=np.abs(a[after[pair]]-a[before[pair]])
    out={}
    for r,name in enumerate(('cpu','mem')):
        out[name]=dict(shortage=float(np.nansum(shortage[:,:,r])/count),
                       waste=float(np.nansum(waste[:,:,r])/count),
                       shortage_rate=float(np.sum(shortage[:,:,r]>EPS)/count),
                       demand_sum=float(np.nansum(d.y[:,:,r])),
                       allocated_mean=float(a[:,r].mean()),
                       change_mean=float(delta[:,r].mean()) if len(delta) else None,
                       change_rate=float((delta[:,r]>EPS).mean()) if len(delta) else None,
                       future_overbook_mean=float(np.nansum(fover[:,:,r])/fcount) if fcount else None,
                       future_overbook_rate=float(np.sum(fover[:,:,r]>EPS)/fcount) if fcount else None)
    return dict(metrics=out,observed_task_slots=count,audited_future_server_slots=fcount,
                consecutive_task_pairs=len(delta),decision_groups=len(d.offsets))
