"""Worker-side summaries. Keep all overlapping windows of a server together."""
import csv
import json
import zipfile

import numpy as np

from ax_features import TYPES
from collect_results import require
from study_plan import PAIR, LEARNED
from post_forecast import BASELINES


def strata(codes,n):
    yield "all",np.arange(n,dtype=np.int32)
    for k in sorted(codes.files):
        names=TYPES if k=="type" else ["low","middle","high","undefined"]
        column=codes[k]
        require(column.shape==(n,) and (column<len(names)).all(),"Invalid stratum encoding")
        for i,label in enumerate(names):
            ids=np.flatnonzero(column==i).astype(np.int32)
            if len(ids):
                yield k+"/"+label,ids


def summarize_errors(err,task,server,ids):
    sub=err[ids]
    abs_sum=np.abs(sub).sum(0,dtype=np.float64)
    square=np.square(sub)
    sq_sum=square.sum(0,dtype=np.float64)
    abs_window=np.abs(sub).mean((1,2),dtype=np.float64)
    sq_window=square.mean((1,2),dtype=np.float64)
    macro={}
    for name,index in (("task",task[ids]),("server",server[ids])):
        counts=np.bincount(index)
        present=counts>0
        a=np.bincount(index,abs_window)
        s=np.bincount(index,sq_window)
        macro[name]=(float(np.mean(a[present]/counts[present])),float(np.sqrt(s[present]/counts[present]).mean()))
    return abs_sum/len(ids),sq_sum/len(ids),macro,a,s,counts


def analyze(args,view,keys,codes,forecasts,work):
    ds,seed=args["dataset"],args["seed"]
    n=len(view)
    task=view.source.task[view.starts].astype(np.int32)
    names,server_for_task=np.unique(np.asarray([str(k[0]) for k in keys]),return_inverse=True)
    server=server_for_task[task]
    groups=list(strata(codes,n))
    truth=np.empty((n,6,2),np.float32)
    for lo in range(0,n,16384):
        sl=slice(lo,lo+16384)
        truth[sl]=view.batch(sl)[1]
    native=[(m,"native") for m in (*BASELINES,*LEARNED)]
    best=np.full(n,np.inf)
    ties=np.zeros(n,dtype=np.int16)
    for key in native:
        p=forecasts[key]
        require(p.shape==truth.shape and p.dtype==np.float32 and np.isfinite(p).all(),"Incomplete prediction")
        mae=np.abs(p-truth).mean((1,2),dtype=np.float64)
        better=mae<best
        ties[better]=0
        np.minimum(best,mae,out=best)
        ties+=(mae==best)
    models=sorted(forecasts)
    shape=(len(models),len(groups),len(names))
    sums=np.zeros(shape)
    squares=np.zeros(shape)
    counts=np.zeros(shape[1:],dtype=np.int64)
    win=np.zeros(len(groups))
    group_sizes=[(len(ids),len(np.unique(task[ids])),len(np.unique(server[ids]))) for _,ids in groups]
    for gi,(_,ids) in enumerate(groups):
        win[gi]=best[ids].mean()
    path=work/"performance.csv"
    fields=["dataset","seed","model","variant","stratum","aggregation","resource","horizon","windows","tasks",
            "servers","mae","rmse","best_frequency","oracle_mae"]
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(fields)
        for mi,(m,v) in enumerate(models):
            err=forecasts[m,v]-truth
            require(err.shape==truth.shape and np.isfinite(err).all(),"Invalid paired evaluation")
            wins=(np.abs(err).mean((1,2),dtype=np.float64)==best)/ties if v=="native" else None
            for gi,(group,ids) in enumerate(groups):
                mae,mse,macro,server_sum,server_sq,server_n=summarize_errors(err,task,server,ids)
                sums[mi,gi,:len(server_sum)]=server_sum
                squares[mi,gi,:len(server_sq)]=server_sq
                counts[gi,:len(server_n)]=server_n
                head=[ds,seed,m,v,group]
                size=group_sizes[gi]
                writer.writerow([*head,"micro","both",0,*size,mae.mean(),np.sqrt(mse.mean()),
                                 wins[ids].mean() if wins is not None else "",win[gi]])
                for resource,c in zip(PAIR,range(2)):
                    writer.writerow([*head,"micro",resource,0,*size,mae[:,c].mean(),np.sqrt(mse[:,c].mean()),"",""])
                    for h in range(6):
                        writer.writerow([*head,"micro",resource,h+1,*size,mae[h,c],np.sqrt(mse[h,c]),"",""])
                for level,(a,r) in macro.items():
                    writer.writerow([*head,level,"both",0,*size,a,r,"",""])
    np.savez_compressed(work/"servers.npz",sums=sums,squares=squares,counts=counts,servers=names,
                        groups=[g for g,_ in groups],models=np.array(models))
    with zipfile.ZipFile(work/"tables.zip","w",zipfile.ZIP_DEFLATED) as z:
        for name in ("performance.csv","servers.npz"):
            z.write(work/name,name)
    return dict(dataset=ds,seed=seed,cohort=view.audit,models=models,windows=n,servers=len(np.unique(server)),
                strata=len(groups))
