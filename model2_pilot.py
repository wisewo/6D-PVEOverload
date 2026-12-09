"""Remote pilot: forecast and allocate on days 4/5; final test remains sealed."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path
import time
import runpy

import numpy as np
import torch
import lightgbm

from dataset_smoke import DATASET_ID
from remote_data import download_verified_dataset,get_cache
from repo_smoke import checkout_sha
from model1 import build_model
from model1_stage2_plan import source_ok
from model2_core import H,F,COLS,MARGINS,ALPHA,decisions,project,features,fit_quantiles,evaluate

PROJECT='6D-PVEOverload/Experiments'
POLICIES=('rule-persistence','rule-moving_average','rule-lstm','rule-transformer',
          'rule-hybrid','learned-persistence','learned-lstm')


def load_forecaster(Task,task_id,model,dataset,device):
    source=Task.get_task(task_id=task_id)
    if str(source.get_status()).split('.')[-1] not in ('completed','published'):
        raise RuntimeError('Forecast checkpoint is not from a completed task')
    report=json.loads(Path(source.artifacts['model1_metrics'].get_local_copy()).read_text(encoding='utf-8'))
    if not source_ok(report,model,'joint',dataset):
        raise RuntimeError(f'Unverified source {task_id}')
    path=Path(source.artifacts['model1_checkpoint'].get_local_copy())
    ck=torch.load(path,map_location='cpu',weights_only=True)
    if json.loads(json.dumps(ck['report']))!=report:
        raise RuntimeError('Checkpoint metadata mismatch')
    net=build_model(model,2,2)
    net.load_state_dict(ck['state_dict'],strict=True)
    net.to(device).eval()
    mean=torch.as_tensor(np.asarray(report['train_stats']['mean'],np.float32)[list(COLS)],device=device)
    scale=torch.as_tensor(np.asarray(report['train_stats']['scale'],np.float32)[list(COLS)],device=device)
    if not torch.isfinite(mean).all() or not torch.isfinite(scale).all() or (scale<=0).any():
        raise RuntimeError('Invalid normalization')
    return (net,mean,scale),dict(task_id=task_id,sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def forecast(values,d,nets,device):
    n=len(d.last)
    summaries=np.empty((n,8),np.float32)
    preds={key:np.empty((n,F,2),np.float32) for key in ('persistence','moving_average','lstm','transformer')}
    with torch.inference_mode():
        for lo in range(0,n,2048):
            sl=slice(lo,min(lo+2048,n))
            x=values[d.last[sl,None]-np.arange(H-1,-1,-1)[None,:]][:,:,COLS]
            summaries[sl]=np.concatenate([x[:,-1],x.mean(1),x.std(1),x.max(1)],1)
            preds['persistence'][sl]=x[:,-1:, :]
            preds['moving_average'][sl]=x.mean(1,keepdims=True)
            tx=torch.from_numpy(x).to(device)
            for key,(net,mean,scale) in nets.items():
                preds[key][sl]=(net((tx-mean)/scale)*scale+mean).clamp(0,1).cpu().numpy()
    if not all(np.isfinite(p).all() for p in preds.values()):
        raise RuntimeError('Nonfinite forecast')
    preds['hybrid']=np.stack([preds['lstm'][:,:,0],preds['persistence'][:,:,1]],axis=-1)
    return summaries,preds


def load_arrays(cache):
    def load(name):
        return np.load(cache/(name+'.npy'),mmap_mode='r')
    ids=json.loads((cache/'server_ids.json').read_text(encoding='utf-8'))
    keys=json.loads((cache/'task_keys.json').read_text(encoding='utf-8'))
    lookup={sid:i for i,sid in enumerate(ids)}
    return (load('values'),load('task_index'),load('segment'),load('window'),load('real'),
            np.asarray([lookup[k[0]] for k in keys],dtype=np.int32),
            load('server_values'),load('server_usable'))


def main():
    from clearml import Task
    task=Task.init(project_name=PROJECT,task_name='model2-pilot',task_type=Task.TaskTypes.training,
                   reuse_last_task_id=False,auto_connect_frameworks={'pytorch':False})
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',default='')
    p.add_argument('--lstm-task',default='')
    p.add_argument('--transformer-task',default='')
    args=p.parse_args()
    if args.dataset not in ('alibaba','borg') or task.name!=f'm2-pilot-v1-{args.dataset}' or not args.lstm_task or not args.transformer_task:
        raise RuntimeError('Task name and runtime argument contract mismatch')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for pilot inference')
    torch.manual_seed(20261209)
    device=torch.device('cuda')
    print(f'MODEL2_START dataset={args.dataset} commit={checkout_sha()} GPU={torch.cuda.get_device_name(0)}',flush=True)
    # Run the identical committed synthetic checks inside the actual worker environment.
    runpy.run_path(str(Path(__file__).resolve().parent / 'tests' / 'test_model2_core.py'))
    nets={}; lineage={}
    for model,tid in [('lstm',args.lstm_task),('transformer',args.transformer_task)]:
        nets[model],lineage[model]=load_forecaster(Task,tid,model,args.dataset,device)
    root=download_verified_dataset()
    cache=get_cache(args.dataset,root)
    arrays=load_arrays(cache)
    print('MODEL2_CACHE_READY',args.dataset,flush=True)
    tr=decisions(*arrays,3)
    va=decisions(*arrays,4)
    print('DECISION_COVERAGE',json.dumps({'m2_train':tr.audit,'val':va.audit}),flush=True)
    tick=time.perf_counter()
    xt,pt=forecast(arrays[0],tr,nets,device)
    xv,pv=forecast(arrays[0],va,nets,device)
    forecast_seconds=time.perf_counter()-tick
    requests={'rule-'+k:v.max(1) for k,v in pv.items()}
    logger=task.get_logger()
    learned_times={}
    with tempfile.TemporaryDirectory() as tmp:
        for model in ('persistence','lstm'):
            tick=time.perf_counter()
            print('MODEL2_FIT_START',args.dataset,model,flush=True)
            boosters=fit_quantiles(features(xt,pt[model],tr),tr)
            x=features(xv,pv[model],va)
            requests['learned-'+model]=np.column_stack([b.predict(x,num_threads=4) for b in boosters])
            learned_times[model]=time.perf_counter()-tick
            print('MODEL2_FIT_DONE',args.dataset,model,learned_times[model],flush=True)
            for name,b in zip(('cpu','mem'),boosters):
                path=Path(tmp)/f'{model}_{name}.txt'
                b.save_model(str(path))
                if not task.upload_artifact(f'm2_{model}_{name}',artifact_object=str(path),wait_on_upload=True):
                    raise RuntimeError('Model 2 booster upload failed')
        if set(requests)!=set(POLICIES):
            raise RuntimeError('Policy matrix incomplete')
        results={}
        for policy,request in requests.items():
            results[policy]=[]
            for idx,margin in enumerate(MARGINS):
                # Same margin grid and proportional capacity constraint for every policy.
                allocation=project(np.maximum(request,0)*(1+margin),va)
                score=evaluate(allocation,va)
                results[policy].append(dict(margin=margin,**score))
                for resource,metrics in score['metrics'].items():
                    for k in ('shortage','waste','shortage_rate','change_mean','future_overbook_mean'):
                        if metrics[k] is not None:
                            logger.report_scalar(f'{resource}/{k}',policy,iteration=idx,value=metrics[k])
        report=dict(schema='model2-pilot-v1',dataset=args.dataset,dataset_id=DATASET_ID,
                    commit=checkout_sha(),sources=lineage,train_day=4,validation_day=5,
                    decision_interval_minutes=30,history_minutes=120,
                    alpha=ALPHA,margins=list(MARGINS),coverage={'m2_train':tr.audit,'val':va.audit},
                    forecast_seconds=forecast_seconds,learned_fit_and_predict_seconds=learned_times,
                    lightgbm_version=lightgbm.__version__,torch_version=str(torch.__version__),
                    metrics_units='server capacity ratio',results=results)
        path=Path(tmp)/'model2_pilot_metrics.json'
        path.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
        if not task.upload_artifact('model2_pilot_metrics',artifact_object=str(path),wait_on_upload=True):
            raise RuntimeError('Pilot report upload failed')
    print('MODEL2_PILOT_PASS',args.dataset,flush=True)
    task.close()


if __name__=='__main__':
    main()
