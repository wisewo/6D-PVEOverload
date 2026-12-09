"""Last validation-only experiment; no expert retraining, day 6 untouched."""
import argparse,json,math,tempfile,time,zipfile
from pathlib import Path
import numpy as np
import torch
import lightgbm
from model2_pilot import load_forecaster,load_arrays,PROJECT
from model2_core import project,evaluate,MARGINS
from remote_data import download_verified_dataset,get_cache
from dataset_smoke import DATASET_ID
from repo_smoke import checkout_sha
from router_experiment import prepare
from router_core import EXPERTS,RESOURCES,score
from allocation_router import (WEIGHTS,ACTIONS,CONTEXT_NAMES,context,requests,targets,
                               train,route,selected_request,weighted_cost,self_test)

ROUTER_REV='f0b2f5c2aa3cf879db2916a3c15a53e36a3356c1'
M2_REV='7b447a77674e2829fc3456aecfd5a6e368d9e871'
SOURCE_IDS={
    'alibaba':('1034311c1fd34a1cbc951b63c2cbf334','901b29218c874900ab8137e8f762de80'),
    'borg':('84f7886d4e89414ea94c9e8bb2196af0','aa7c09ccef6e49b3844577f4d2788d18')}
OLD_ROUTER=('rule-trend','classification','regression')
OLD_M2=('learned-persistence','learned-lstm')
BASELINES=EXPERTS+('fixed-day4','history-q90','history-max')+OLD_ROUTER+OLD_M2
EXPECTED={'alibaba':(71206,73997,74187,444722,28060,4750),
          'borg':(271330,274365,277675,1656319,18407,4262)}

def report_from(Task,tid,artifact,revision,schema,ds,lineage):
    t=Task.get_task(task_id=tid)
    if str(t.get_status()).split('.')[-1] not in ('completed','published'):
        raise RuntimeError('Prior task not complete: '+tid)
    report=json.loads(Path(t.artifacts[artifact].get_local_copy()).read_text(encoding='utf-8'))
    if (report['schema'],report['commit'],report['dataset'],report['dataset_id'],report['sources'])!=(schema,revision,ds,DATASET_ID,lineage):
        raise RuntimeError('Prior report lineage mismatch: '+tid)
    return report

def hist_requests(values,d):
    a=np.empty((len(d.last),2),np.float64)
    b=np.empty_like(a)
    for i in range(0,len(a),8192):
        sl=slice(i,min(i+8192,len(a)))
        h=values[d.last[sl,None]-np.arange(23,-1,-1)[None,:]][:,:,[0,2]]
        a[sl]=np.quantile(h,.9,axis=1)
        b[sl]=h.max(1)
    return {'history-q90':a,'history-max':b}

def checked_score(s,d):
    expected=(d.audit['observed_task_slots'],d.audit['audited_future_server_slots'],d.audit['decision_groups'])
    if (s['observed_task_slots'],s['audited_future_server_slots'],s['decision_groups'])!=expected:
        raise RuntimeError('Evaluation denominator mismatch')
    return dict(s,weighted_cost=weighted_cost(s))

def compare_scores(a,b):
    for r in RESOURCES:
        for k,v in a['metrics'][r].items():
            z=b['metrics'][r][k]
            if v is None or z is None:
                if v!=z: raise RuntimeError('Prior metric mismatch')
            elif not math.isclose(v,z,rel_tol=1e-6,abs_tol=1e-10):
                raise RuntimeError(f'Prior metric mismatch {r}/{k}: {v}, {z}')

def main():
    from clearml import Task
    task=Task.init(project_name=PROJECT,task_name='allocation-router-v1',task_type=Task.TaskTypes.training,
                   reuse_last_task_id=False,auto_connect_frameworks={'pytorch':False})
    parser=argparse.ArgumentParser()
    for k in ('dataset','lstm-task','transformer-task'):
        parser.add_argument('--'+k,default='')
    args=parser.parse_args()
    if args.dataset not in SOURCE_IDS or task.name!='allocation-router-v1-'+args.dataset:
        raise RuntimeError('Task name/dataset mismatch')
    self_test()
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    torch.manual_seed(20261209)
    device=torch.device('cuda')
    nets={};lineage={}
    for m in ('lstm','transformer'):
        nets[m],lineage[m]=load_forecaster(Task,getattr(args,m+'_task'),m,args.dataset,device)
    arrays=load_arrays(get_cache(args.dataset,download_verified_dataset()))
    d,x,p,keep,cost=prepare(arrays,nets,device,3)
    if int(keep.sum())!=EXPECTED[args.dataset][0]: raise RuntimeError('Day 4 cohort mismatch')
    tr=dict(complete_samples=int(keep.sum()),coverage=d.audit)
    x=context(x,d)
    y=targets(requests(p),d,keep)
    tick=time.perf_counter()
    models=train(x[keep],y)
    fit_seconds=time.perf_counter()-tick
    print('ALLOCATION_ROUTER_FIT_DONE',fit_seconds,flush=True)
    del d,x,p,keep,cost,y
    d,x,p,keep,cost=prepare(arrays,nets,device,4)
    cv=d.audit
    if (int(keep.sum()),cv['decision_tasks'],cv['observed_task_slots'],cv['audited_future_server_slots'],cv['decision_groups'])!=EXPECTED[args.dataset][1:]:
        raise RuntimeError('Day 5 cohort mismatch')
    req=requests(p)
    tick=time.perf_counter()
    choices=route(context(x,d),models)
    inference_seconds=time.perf_counter()-tick
    policies={};selection={};forecast_scores={}
    def evaluate_requests(a):
        return [checked_score(dict(margin=g,**evaluate(project(a*(1+g),d),d)),d) for g in MARGINS]
    for i,m in enumerate(EXPERTS):
        policies[m]=evaluate_requests(p[i].max(1))
    policies['fixed-day4']=evaluate_requests(np.column_stack([p[2,:,:,0].max(1),p[0,:,:,1].max(1)]))
    for name,a in hist_requests(arrays[0],d).items():
        policies[name]=evaluate_requests(a)
    # Reuse exact same-cohort prior results, no extra fit. First reproduce all
    # fixed experts and the hybrid from the old router run to verify consistency.
    rt,mt=SOURCE_IDS[args.dataset]
    old=report_from(Task,rt,'router_metrics',ROUTER_REV,'router-v1',args.dataset,lineage)
    oldm=report_from(Task,mt,'model2_pilot_metrics',M2_REV,'model2-pilot-v1',args.dataset,lineage)
    if old['validation']['coverage']!=d.audit or oldm['coverage']['val']!=d.audit:
        raise RuntimeError('Prior decision cohort mismatch')
    oldalloc=old['validation']['allocation']
    for name in EXPERTS+('fixed-day4',):
        for a,b in zip(policies[name],oldalloc[name]):
            if a['margin']!=b['margin']: raise RuntimeError('Prior margin mismatch')
            compare_scores(a,b)
    for name in EXPERTS:
        for a,b in zip(policies[name],oldm['results']['rule-'+name]):
            if a['margin']!=b['margin']: raise RuntimeError('Pilot margin mismatch')
            compare_scores(a,b)
    for name in OLD_ROUTER:
        policies[name]=[checked_score(s,d) for s in oldalloc[name]]
    for name in OLD_M2:
        policies[name]=[checked_score(s,d) for s in oldm['results'][name]]
    for w,c in choices.items():
        name='cost-router-'+str(w)
        a=project(selected_request(req,c),d)
        policies[name]=[checked_score(dict(margin=None,**evaluate(a,d)),d)]
        selection[name]={r:np.bincount(c[:,i],minlength=len(ACTIONS)).tolist() for i,r in enumerate(RESOURCES)}
        forecast_scores[name]=score(p,c//len(MARGINS),d.y,keep,cost)
    assert set(policies)==set(BASELINES)|{'cost-router-4','cost-router-9'}
    for name,scores in policies.items():
        for j,s in enumerate(scores):
            for w,resources in s['weighted_cost'].items():
                for r,v in resources.items():
                    task.get_logger().report_scalar(f'cost-{w}/{r}',name,iteration=j,value=v)
        print('ALLOCATION_POLICY_DONE',name,flush=True)
    report=dict(schema='allocation-router-v1',dataset=args.dataset,dataset_id=DATASET_ID,commit=checkout_sha(),
                sources=lineage,prior_tasks=dict(router=rt,model2=mt),experts=list(EXPERTS),
                weights=list(WEIGHTS),primary_weight=9,margins=list(MARGINS),actions=[list(a) for a in ACTIONS],
                feature_names=CONTEXT_NAMES+['margin'],train_day=4,val_day=5,seed=20261209,boost_rounds=100,
                fit_seconds=fit_seconds,inference_seconds=inference_seconds,train=tr,
                validation=dict(complete_samples=int(keep.sum()),coverage=d.audit,policies=policies,
                                action_counts=selection,forecast_scores=forecast_scores),
                metrics_units='server capacity ratio',weighted_cost_units='fraction of observed total demand',
                lightgbm_version=lightgbm.__version__)
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        path=tmp/'allocation_router_metrics.json'
        path.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
        bundle=tmp/'allocation_router_models.zip'
        with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for name,model in models.items():
                z.writestr(name+'.txt',model.model_to_string())
            z.writestr('manifest.json',json.dumps({k:report[k] for k in ('schema','dataset','dataset_id','commit','sources','actions','feature_names','train','seed','boost_rounds')}))
        for name,pth in [('allocation_router_metrics',path),('allocation_router_models',bundle)]:
            if not task.upload_artifact(name,artifact_object=str(pth),wait_on_upload=True):
                raise RuntimeError('Artifact upload failed: '+name)
    print('ALLOCATION_ROUTER_PASS',args.dataset,flush=True)
    task.close()

if __name__=='__main__': main()
