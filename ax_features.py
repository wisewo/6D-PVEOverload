"""Fit descriptive strata on training histories only. Labels are never an argument."""
import json
import warnings
from pathlib import Path

import numpy as np

from data_pipeline import DAY, FEATURES
from study_plan import PAIR

COLS = [FEATURES.index(k) for k in PAIR]
TYPES = ["other","stable","repeating","trending","bursty","intermittent","idle"]


def histories(data, starts):
    return data.values[(starts[:,None]+np.arange(24))[:,:,None],COLS]


def corr(x,y):
    a=x-x.mean(1,keepdims=True)
    b=y-y.mean(1,keepdims=True)
    den=np.sqrt((a*a).sum(1)*(b*b).sum(1))
    return np.divide((a*b).sum(1),den,out=np.full_like(den,np.nan),where=den>1e-12)


def finite_max(items):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        return np.nanmax(items,axis=0)


def descriptors(x,mean,scale,spikes):
    x=x.astype(np.float64)
    mu,sd=x.mean(1),x.std(1)
    delta=np.diff(x,axis=1)
    features={}
    t=np.arange(24)-11.5
    slopes=np.einsum("btc,t->bc",x,t)/np.dot(t,t)
    repeat=[]
    transitions=[]
    for c,name in enumerate(("cpu","mem")):
        z=x[:,:,c]
        active=z>0
        switching=(active[:,1:]!=active[:,:-1]).mean(1)
        transitions.append(switching)
        features[f"{name}_active_fraction"]=active.mean(1)
        features[f"{name}_switch_frequency"]=switching
        features[f"{name}_signed_change"]=z[:,-1]-z[:,0]
        lags=[corr(z[:,:-k],z[:,k:]) for k in (1,3,6,12)]
        for k,v in zip((1,3,6,12),lags):
            features[f"{name}_acf{k}"]=v
        repeat.append(finite_max(lags[1:]))
        features.update({f"{name}_mean":mu[:,c],f"{name}_sd":sd[:,c],
                         f"{name}_mean_abs_delta":np.abs(delta[:,:,c]).mean(1),
                         f"{name}_spike_frequency":(delta[:,:,c]>spikes[c]).mean(1),
                         f"{name}_slope":slopes[:,c],f"{name}_zero":(z==0).mean(1),
                         f"{name}_level_gap":(mu[:,c]-mean[c])/scale[c],
                         f"{name}_scale_gap":sd[:,c]/scale[c]-1})
    for lag in (-3,-2,-1,0,1,2,3):
        cpu,mem=x[:,:,0],x[:,:,1]
        if lag>0:
            cpu,mem=cpu[:,:-lag],mem[:,lag:]
        elif lag<0:
            cpu,mem=cpu[:,-lag:],mem[:,:lag]
        features[f"cpu_mem_lag{lag}"]=corr(cpu,mem)
    features["level_gap"]=(np.abs(mu-mean)/scale).mean(1)
    features["volatility"]=(sd/scale).mean(1)
    features["trend_strength"]=(np.abs(slopes)*23/scale).mean(1)
    features["repeat_strength"]=finite_max(repeat)
    features["spike_frequency"]=((delta>spikes).mean(1)).max(1)
    features["switch_frequency"]=np.maximum(*transitions)
    features["zero_fraction"]=(x==0).mean(1).max(1)
    return features


def fit_rules(data):
    train=data.view([1,2,3],24,6,PAIR,PAIR,65536,162412)
    moments=data.moments([1,2,3])
    mean=np.array(moments["mean"])[COLS]
    scale=np.array(moments["scale"])[COLS]
    x=histories(data,train.starts)
    spikes=np.quantile(np.abs(np.diff(x,axis=1)),.95,axis=(0,1))
    values=descriptors(x,mean,scale,spikes)
    bounds={}
    for k,v in values.items():
        valid=v[np.isfinite(v)]
        bounds[k]=np.quantile(valid,[1/3,2/3]).tolist() if len(valid) else []
    return dict(days=[1,2,3],fit_cohort=train.audit,mean=mean.tolist(),scale=scale.tolist(),
                spike_threshold=spikes.tolist(),bounds=bounds)


def classify(values,rules):
    bins={}
    for k,v in values.items():
        edges=rules["bounds"][k]
        # Tied cuts have no middle interval. Keep equal values in the low bin.
        codes=np.full(len(v),3,dtype=np.uint8)
        if edges:
            codes[np.isfinite(v)]=np.searchsorted(edges,v[np.isfinite(v)],side="left")
        bins[k]=codes
    kind=np.zeros(len(codes),dtype=np.uint8)
    kind[bins["volatility"]==0]=1
    for i,k in enumerate(("repeat_strength","trend_strength","spike_frequency","switch_frequency"),2):
        kind[(bins[k]==2)&(values[k]>0)]=i
    kind[(values["cpu_zero"]==1)&(values["mem_zero"]==1)]=TYPES.index("idle")
    bins["type"]=kind
    return bins


def task_moments(data):
    # Between-task moments from observed train rows, independent of overlapping windows.
    n=int(data.task.max())+1
    counts=np.zeros(n,dtype=np.int64)
    sums=np.zeros((2,n))
    squares=np.zeros_like(sums)
    for lo in range(0,len(data.windows),250000):
        sl=slice(lo,lo+250000)
        idx=lo+np.flatnonzero(data.real[sl] & (data.windows[sl]>=0) & (data.windows[sl]<3*DAY))
        ids=data.task[idx]
        counts+=np.bincount(ids,minlength=n)
        for c,column in enumerate(COLS):
            v=data.values[idx,column].astype(float)
            sums[c]+=np.bincount(ids,v,minlength=n)
            squares[c]+=np.bincount(ids,v*v,minlength=n)
    keep=counts>0
    mu=sums[:,keep]/counts[keep]
    var=np.maximum(0,squares[:,keep]/counts[keep]-mu**2)
    summary={name:dict(tasks=int(keep.sum()),mean_quantiles=np.quantile(mu[c],[.1,.5,.9]).tolist(),
                      variance_quantiles=np.quantile(var[c],[.1,.5,.9]).tolist(),
                      between_task_sd=float(mu[c].std())) for c,name in enumerate(PAIR)}
    features={}
    for c,name in enumerate(("cpu","mem")):
        for suffix,observed in (("mean",mu[c]),("variance",var[c])):
            v=np.full(n,np.nan)
            v[keep]=observed
            features[f"train_task_{name}_{suffix}"]=v
    return summary,features


def make_features(data,view,dest):
    rules=fit_rules(data)
    task_stats,task_features=task_moments(data)
    for name,v in task_features.items():
        rules["bounds"][name]=np.quantile(v[np.isfinite(v)],[1/3,2/3]).tolist()
    bins={}
    moments={}
    for lo in range(0,len(view),8192):
        sl=slice(lo,lo+8192)
        v=descriptors(histories(data,view.starts[sl]),rules["mean"],rules["scale"],rules["spike_threshold"])
        ids=data.task[view.starts[sl]]
        v.update({name:values[ids] for name,values in task_features.items()})
        for k,code in classify(v,rules).items():
            if k not in bins:
                bins[k]=np.empty(len(view),dtype="u1")
            bins[k][sl]=code
        for k,x in v.items():
            x=x[np.isfinite(x)]
            moments.setdefault(k,np.zeros(3))[:] += (len(x),x.sum(),x@x)
    np.savez_compressed(dest,**bins)
    return dict(dataset=data.name,cohort=view.audit,rules=rules,task_statistics=task_stats,
                moments={k:v.tolist() for k,v in moments.items()},
                counts={k:np.bincount(v,minlength=len(TYPES) if k=="type" else 4).tolist() for k,v in bins.items()})
