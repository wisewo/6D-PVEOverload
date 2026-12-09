"""Fit workload routers on day 4; evaluate on day 5 without re-training experts."""
import argparse,json,tempfile,time,zipfile
from pathlib import Path
import numpy as np
import torch
import lightgbm
from model2_pilot import load_forecaster,load_arrays,forecast,PROJECT
from model2_core import decisions,project,evaluate,MARGINS
from remote_data import download_verified_dataset,get_cache
from dataset_smoke import DATASET_ID
from repo_smoke import checkout_sha
from router_core import (EXPERTS,RESOURCES,FEATURE_NAMES,POLICIES,profile,losses,choose,
                         fit_rules,apply_rules,train,route,score,self_test)

def features(values,d):
    x=np.empty((len(d.last),len(FEATURE_NAMES)),np.float32)
    for i in range(0,len(x),8192):
        sl=slice(i,min(i+8192,len(x)))
        hist=values[d.last[sl,None]-np.arange(23,-1,-1)[None,:]][:,:,[0,2]]
        x[sl]=profile(hist)
    return x

def prepare(arrays,nets,device,day):
    d=decisions(*arrays,day)
    x=features(arrays[0],d)
    _,preds=forecast(arrays[0],d,nets,device)
    p=np.stack([preds[m] for m in EXPERTS])
    keep=d.observed.all(1)
    if not keep.any():
        raise RuntimeError('No complete target horizons')
    cost=losses(p[:,keep],d.y[keep])
    print('ROUTER_DATA_READY',day+1,len(x),int(keep.sum()),flush=True)
    return d,x,p,keep,cost

def main():
    from clearml import Task
    task=Task.init(project_name=PROJECT,task_name='router-v1',task_type=Task.TaskTypes.training,
                   reuse_last_task_id=False,auto_connect_frameworks={'pytorch':False})
    parser=argparse.ArgumentParser()
    for k in ('dataset','lstm-task','transformer-task'):
        parser.add_argument('--'+k,default='')
    args=parser.parse_args()
    if args.dataset not in ('alibaba','borg') or task.name!='router-v1-'+args.dataset:
        raise RuntimeError('Task name/dataset mismatch')
    self_test()
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    torch.manual_seed(20261209)
    device=torch.device('cuda')
    nets={}; lineage={}
    for m in ('lstm','transformer'):
        nets[m],lineage[m]=load_forecaster(Task,getattr(args,m+'_task'),m,args.dataset,device)
    arrays=load_arrays(get_cache(args.dataset,download_verified_dataset()))
    d,x,p,keep,cost=prepare(arrays,nets,device,3)
    fixed,rules=fit_rules(x[keep],cost)
    tr=dict(complete_samples=int(keep.sum()),coverage=d.audit,
            fixed_experts=[EXPERTS[i] for i in fixed],
            winner_counts={r:np.bincount(cost[:,i].argmin(1),minlength=4).tolist() for i,r in enumerate(RESOURCES)})
    tick=time.perf_counter()
    models=train(x[keep],cost)
    fit_seconds=time.perf_counter()-tick
    print('ROUTER_FIT_DONE',fit_seconds,flush=True)
    del d,x,p,keep,cost
    # Model selection, feature thresholds and fitting have finished before reading day 5.
    d,x,p,keep,cost=prepare(arrays,nets,device,4)
    n=len(x)
    choices={m:np.full((n,2),i,dtype=np.int64) for i,m in enumerate(EXPERTS)}
    choices['fixed-day4']=np.tile(fixed,(n,1))
    choices.update(apply_rules(x,rules))
    tick=time.perf_counter()
    choices.update(route(x,models))
    router_seconds=time.perf_counter()-tick
    # Hindsight-only diagnostic; same complete-label mask as Oracle v1.
    oracle=np.zeros((n,2),dtype=np.int64)
    oracle[keep]=cost.argmin(2)
    choices['oracle-mae']=oracle
    if set(choices)!=set(POLICIES): raise RuntimeError('Incomplete policy matrix')
    scores={}; allocation={}
    logger=task.get_logger()
    for j,name in enumerate(POLICIES):
        c=choices[name]
        scores[name]=score(p,c,d.y,keep,cost)
        pred=choose(p,c)
        allocation[name]=[dict(margin=g,**evaluate(project(pred.max(1)*(1+g),d),d)) for g in MARGINS]
        for r in RESOURCES:
            for k in ('mae','rmse','mean_regret','oracle_match'):
                logger.report_scalar(f'{r}/{k}',name,iteration=0,value=scores[name][r][k])
        print('ROUTER_POLICY_DONE',name,flush=True)
    for r in RESOURCES:
        if scores['oracle-mae'][r]['mae']>min(scores[m][r]['mae'] for m in EXPERTS)+1e-10:
            raise RuntimeError('Oracle invariant violated')
    importance={name:dict(zip(FEATURE_NAMES,model.feature_importance(importance_type='gain').tolist()))
                for name,model in models.items()}
    report=dict(schema='router-v1',dataset=args.dataset,dataset_id=DATASET_ID,commit=checkout_sha(),
                sources=lineage,experts=list(EXPERTS),feature_names=FEATURE_NAMES,train_day=4,val_day=5,
                seed=20261209,boost_rounds=100,fit_seconds=fit_seconds,router_inference_seconds=router_seconds,
                train=tr,validation=dict(complete_samples=int(keep.sum()),coverage=d.audit,scores=scores,
                                          allocation=allocation),
                rules=rules,margins=list(MARGINS),feature_importance_gain=importance,
                lightgbm_version=lightgbm.__version__,metrics_units='server capacity ratio')
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        path=tmp/'router_metrics.json'
        path.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
        bundle=tmp/'router_models.zip'
        with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for name,model in models.items():
                z.writestr(name+'.txt',model.model_to_string())
            z.writestr('manifest.json',json.dumps({k:report[k] for k in ('schema','dataset','dataset_id','commit','sources','experts','feature_names','rules','train','seed','boost_rounds')}))
        for name,pth in [('router_metrics',path),('router_models',bundle)]:
            if not task.upload_artifact(name,artifact_object=str(pth),wait_on_upload=True):
                raise RuntimeError('Artifact upload failed: '+name)
    print('ROUTER_PASS',args.dataset,flush=True)
    task.close()

if __name__=='__main__': main()
