"""Frozen expert selection diagnostic on Model 2 decision cohorts."""
import argparse,json,tempfile
from pathlib import Path
import numpy as np
import torch
from model2_pilot import load_forecaster,load_arrays,forecast,PROJECT
from model2_core import decisions,project,evaluate,MARGINS
from remote_data import download_verified_dataset,get_cache
from dataset_smoke import DATASET_ID
from repo_smoke import checkout_sha
EXPERTS=('persistence','moving_average','lstm','transformer')

def analyze(p,y):
    # complete future only; choose one expert for all six horizons per resource
    e=p-y[None]
    a=np.abs(e).mean(2); s=(e**2).mean(2)
    out={}
    for r,name in enumerate(('cpu','mem')):
        z=a[:,:,r]; q=s[:,:,r]
        w=z.argmin(0); ws=q.argmin(0)
        ties=np.isclose(z,z.min(0),rtol=0,atol=1e-10)
        out[name]=dict(mae=z.mean(1).tolist(),rmse=np.sqrt(q.mean(1)).tolist(),
            oracle_mae=float(z.min(0).mean()),oracle_rmse=float(np.sqrt(q.min(0).mean())),
            mae_oracle_rmse=float(np.sqrt(q[w,np.arange(len(w))].mean())),
            fractional_wins=(ties/ties.sum(0)).mean(1).tolist())
    return out,a.argmin(0)

def main():
    from clearml import Task
    task=Task.init(project_name=PROJECT,task_name='oracle-v1',task_type=Task.TaskTypes.testing,reuse_last_task_id=False,auto_connect_frameworks={'pytorch':False})
    p=argparse.ArgumentParser()
    for k in ('dataset','lstm-task','transformer-task'): p.add_argument('--'+k,default='')
    args=p.parse_args()
    assert args.dataset in ('alibaba','borg') and task.name=='oracle-v1-'+args.dataset
    device=torch.device('cuda')
    nets={}; lineage={}
    for m in ('lstm','transformer'):
        nets[m],lineage[m]=load_forecaster(Task,getattr(args,m+'_task'),m,args.dataset,device)
    arrays=load_arrays(get_cache(args.dataset,download_verified_dataset()))
    reports={}; edges=None
    for day in (3,4):
        d=decisions(*arrays,day)
        summary,preds=forecast(arrays[0],d,nets,device)
        keep=d.observed.all(1)
        p=np.stack([preds[m][keep] for m in EXPERTS]).astype(np.float64)
        y=d.y[keep]
        scores,w=analyze(p,y)
        # Features from past only; thresholds fit on day 4, reused on day 5.
        x=arrays[0][d.last[keep,None]-np.arange(23,-1,-1)[None,:]][:,:,[0,2]].astype(np.float64)
        delta=np.diff(x,axis=1)
        feats={'level':x.mean(1),'variation':np.abs(delta).mean(1),
               'trend':np.abs(x[:,-1]-x[:,0]),'range':np.ptp(x,axis=1)}
        if edges is None: edges={k:np.quantile(v,[.25,.5,.75],axis=0).tolist() for k,v in feats.items()}
        bins={}
        for k,v in feats.items():
            bins[k]={}
            for r,n in enumerate(('cpu','mem')):
                b=np.searchsorted(np.asarray(edges[k])[:,r],v[:,r],side='right')
                bins[k][n]=[]
                for i in range(4):
                    mask=b==i
                    if mask.any():
                        z,_=analyze(p[:,mask],y[mask])
                        bins[k][n].append(dict(bin=i,n=int(mask.sum()),**z[n]))
        # Preserve full causal cohort and use persistence fallback on incomplete labels.
        # Oracle is hindsight diagnostic, not deployable nor allocation-optimal.
        selected=preds['persistence'].copy()
        for r in range(2): selected[keep,:,r]=p[w[:,r],np.arange(len(y)),:,r]
        policies={m:preds[m] for m in EXPERTS}
        policies['oracle_mae']=selected
        allocation={m:[dict(margin=g,**evaluate(project(v.max(1)*(1+g),d),d)) for g in MARGINS] for m,v in policies.items()}
        reports[str(day+1)]=dict(n=int(keep.sum()),coverage=d.audit,metrics=scores,bins=bins,allocation=allocation)
        print('ORACLE_DAY_DONE',day+1,int(keep.sum()),flush=True)
    report=dict(schema='oracle-v1',dataset=args.dataset,dataset_id=DATASET_ID,commit=checkout_sha(),sources=lineage,experts=list(EXPERTS),edges=edges,days=reports)
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'oracle_metrics.json'
        path.write_text(json.dumps(report,allow_nan=False),encoding='utf-8')
        assert task.upload_artifact('oracle_metrics',artifact_object=str(path),wait_on_upload=True)
    print('ORACLE_PASS',flush=True)
    task.close()
if __name__=='__main__': main()
