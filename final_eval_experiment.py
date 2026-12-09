"""Day-5 diagnostics or locked day-6 test. Reuse all frozen model artifacts."""
import argparse,json,tempfile,zipfile
from pathlib import Path
import numpy as np
import torch
import lightgbm as lgb
from model2_pilot import PROJECT,load_arrays,load_forecaster,forecast
from model2_core import decisions,project,evaluate,features as m2features,MARGINS
from remote_data import get_cache,download_verified_dataset
from dataset_smoke import DATASET_ID
from repo_smoke import checkout_sha
from router_experiment import features
from router_core import EXPERTS,RESOURCES,apply_rules,route as old_route,choose,score,losses
from allocation_router import ACTIONS,CONTEXT_NAMES,context,requests,selected_request,weighted_cost
from allocation_router_experiment import EXPECTED,hist_requests,compare_scores,report_from,ROUTER_REV,M2_REV,SOURCE_IDS
from final_eval_core import action_risks,choices,match_budget,per_server,paired_bootstrap,self_test

REV='fc492eacb3f9797c32e30d6dd93a8a68abd0df73'
IDS={'alibaba':'ae3f1a2eb34b45d4a3408431bfd97207','borg':'23f09451ba8d4cfdaae2e0fc9a01605c'}
FIXED=('persistence','moving_average','lstm','transformer','fixed-day4','history-q90','history-max')
BASELINES=FIXED+('rule-trend','classification','regression','learned-persistence','learned-lstm')

def read_report(Task,ds):
    t=Task.get_task(task_id=IDS[ds])
    if str(t.get_status()).split('.')[-1] not in ('completed','published'):
        raise RuntimeError('Router source incomplete')
    r=json.loads(Path(t.artifacts['allocation_router_metrics'].get_local_copy()).read_text(encoding='utf-8'))
    if (r['schema'],r['dataset'],r['dataset_id'],r['commit'],r['train_day'],r['val_day'])!=('allocation-router-v1',ds,DATASET_ID,REV,4,5):
        raise RuntimeError('Router report provenance mismatch')
    if r['actions']!=[list(a) for a in ACTIONS] or r['feature_names']!=CONTEXT_NAMES+['margin']:
        raise RuntimeError('Router feature/action mismatch')
    return t,r

def load_bundle(t,artifact,r,keys,names,feature_names):
    with zipfile.ZipFile(t.artifacts[artifact].get_local_copy()) as z:
        manifest=json.loads(z.read('manifest.json'))
        if any(manifest[k]!=r[k] for k in keys):
            raise RuntimeError('Model manifest mismatch')
        out={name:lgb.Booster(model_str=z.read(name+'.txt').decode('utf-8')) for name in names}
    if any(b.feature_name()!=feature_names for b in out.values()):
        raise RuntimeError('Booster features mismatch')
    return out

def router_models(t,r):
    names=[f'{e}_{s}_{k}' for e in EXPERTS for s in RESOURCES for k in ('shortage','waste')]
    return load_bundle(t,'allocation_router_models',r,
        ('schema','dataset','dataset_id','commit','sources','actions','feature_names','train','seed','boost_rounds'),
        names,CONTEXT_NAMES+['margin'])

def select_global(reports,names):
    """Equal weight across both datasets and both resources; day 5 only."""
    rows=[]
    for name in names:
        for j,s in enumerate(reports['alibaba']['validation']['policies'][name]):
            g=s['margin']
            values=[]
            for ds in IDS:
                row=reports[ds]['validation']['policies'][name][j]
                if row['margin']!=g: raise RuntimeError('Margin grid mismatch')
                values.extend(row['weighted_cost']['9'][r] for r in RESOURCES)
            if all(v is not None and np.isfinite(v) for v in values):
                rows.append((float(np.mean(values)),name,g))
    if not rows: raise RuntimeError('No valid global policy')
    v,name,g=min(rows,key=lambda row:(row[0],row[1],-1 if row[2] is None else row[2]))
    return dict(policy=name,margin=g,day5_mean_cost9=v)

def request_for(name,g,base):
    return np.maximum(base[name],0)*(1+g)

def summarize(a,d):
    s=evaluate(a,d)
    return dict(s,weighted_cost=weighted_cost(s))

def main():
    from clearml import Task
    task=Task.init(project_name=PROJECT,task_name='final-evaluation-v1',task_type=Task.TaskTypes.testing,
        reuse_last_task_id=False,auto_connect_frameworks={'pytorch':False})
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset',required=True,choices=list(IDS))
    parser.add_argument('--phase',required=True,choices=['validation','final'])
    parser.add_argument('--approve-final',default='no',choices=['yes','no'])
    args=parser.parse_args()
    ds=args.dataset;other=next(k for k in IDS if k!=ds)
    if task.name!=f'final-eval-v1-{args.phase}-{ds}':
        raise RuntimeError('Task name mismatch')
    if args.phase=='final' and args.approve_final!='yes':
        raise RuntimeError('Final phase requires explicit approval')
    self_test()
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    torch.manual_seed(20261209)
    device=torch.device('cuda')
    pairs={k:read_report(Task,k) for k in IDS}
    reports={k:v[1] for k,v in pairs.items()}
    r=reports[ds]
    fixed=select_global(reports,FIXED)
    strongest=select_global(reports,BASELINES)
    winner=select_global(reports,BASELINES+('cost-router-4','cost-router-9'))
    # Primary cost ratio frozen at 9; cost-router-4 remains sensitivity.
    print('FROZEN_DAY5_SELECTION',json.dumps(dict(fixed=fixed,strongest=strongest,winner=winner)),flush=True)
    nets={};lineage={}
    for e in ('lstm','transformer'):
        nets[e],lineage[e]=load_forecaster(Task,r['sources'][e]['task_id'],e,ds,device)
    if lineage!=r['sources']:raise RuntimeError('Forecast lineage mismatch')
    local=router_models(*pairs[ds]);foreign=router_models(*pairs[other])
    arrays=load_arrays(get_cache(ds,download_verified_dataset()))
    day=4 if args.phase=='validation' else 5
    d=decisions(*arrays,day,allow_final=args.phase=='final')
    x=features(arrays[0],d)
    summaries,preds=forecast(arrays[0],d,nets,device)
    p=np.stack([preds[e] for e in EXPERTS])
    req=requests(p)
    keep=d.observed.all(1)
    cost=losses(p[:,keep],d.y[keep])
    if args.phase=='validation':
        cv=d.audit
        if cv!=r['validation']['coverage'] or (int(keep.sum()),cv['decision_tasks'],cv['observed_task_slots'],cv['audited_future_server_slots'],cv['decision_groups'])!=EXPECTED[ds][1:]:
            raise RuntimeError('Day 5 cohort mismatch')
    base={e:preds[e].max(1) for e in EXPERTS}
    base['fixed-day4']=preds['hybrid'].max(1)
    base.update(hist_requests(arrays[0],d))
    # Recreate every pre-existing baseline with frozen artifacts.
    rt,mt=SOURCE_IDS[ds]
    old=report_from(Task,rt,'router_metrics',ROUTER_REV,'router-v1',ds,lineage)
    oldm=report_from(Task,mt,'model2_pilot_metrics',M2_REV,'model2-pilot-v1',ds,lineage)
    t=Task.get_task(task_id=rt)
    old_names=['cls_'+s for s in RESOURCES]+['reg_'+s+'_'+e for s in RESOURCES for e in EXPERTS]
    old_models=load_bundle(t,'router_models',old,
        ('schema','dataset','dataset_id','commit','sources','experts','feature_names','rules','train','seed','boost_rounds'),
        old_names,old['feature_names'])
    old_c=apply_rules(x,old['rules']);old_c.update(old_route(x,old_models))
    for name in ('rule-trend','classification','regression'):
        base[name]=choose(p,old_c[name]).max(1)
    m2=Task.get_task(task_id=mt)
    for e in ('persistence','lstm'):
        xx=m2features(summaries,preds[e],d)
        base['learned-'+e]=np.column_stack([lgb.Booster(model_file=m2.artifacts[f'm2_{e}_{s}'].get_local_copy()).predict(xx,num_threads=4) for s in RESOURCES])
    # One globally chosen static expert+margin for factorial ablation, excluding history baselines.
    anchor=select_global(reports,EXPERTS+('fixed-day4',))
    ee=[2,0] if anchor['policy']=='fixed-day4' else [EXPERTS.index(anchor['policy'])]*2
    gg=MARGINS.index(anchor['margin'])
    fixed_actions=[e*len(MARGINS)+gg for e in ee]
    cx=context(x,d)
    risk=action_risks(cx,local)
    foreign_risk=action_risks(cx,foreign)
    local_c={w:choices(risk,w,fixed_actions) for w in (4,9)}
    foreign_c={w:choices(foreign_risk,w,fixed_actions)['D-full'] for w in (4,9)}
    del risk,foreign_risk
    metrics={};stats={};action_counts={};forecast_scores={}
    def record(name,a,stat=False):
        if name in metrics:raise RuntimeError('Duplicate policy')
        metrics[name]=summarize(a,d)
        if stat:stats[name]=per_server(a,d,arrays[5])
    def base_alloc(sel):
        return project(request_for(sel['policy'],sel['margin'],base),d)
    fixed_a=base_alloc(fixed);strong_a=base_alloc(strongest)
    record('best-fixed',fixed_a,True)
    record('strongest-baseline',strong_a,True)
    # Report all fixed-grid baselines in final too; no test-based selection.
    for name in BASELINES:
        for g in MARGINS:
            a=project(request_for(name,g,base),d)
            key=f'{name}@{g}'
            record(key,a)
            if args.phase=='validation':
                compare_scores(metrics[key],r['validation']['policies'][name][MARGINS.index(g)])
    for w in (4,9):
        for name,c in local_c[w].items():
            key=f'{name}-{w}'
            a=project(selected_request(req,c),d)
            record(key,a,w==9 or name=='D-full')
            action_counts[key]={s:np.bincount(c[:,i],minlength=len(ACTIONS)).tolist() for i,s in enumerate(RESOURCES)}
            if name=='D-full':
                if args.phase=='validation':
                    compare_scores(metrics[key],r['validation']['policies'][f'cost-router-{w}'][0])
                forecast_scores[key]=score(p,c//len(MARGINS),d.y,keep,cost)
                for bn,b in [('best-fixed',fixed_a),('strongest-baseline',strong_a)]:
                    record(f'{key}-matched-{bn}',match_budget(selected_request(req,c),b,d),True)
        c=foreign_c[w];key=f'cross-{other}-{w}'
        record(key,project(selected_request(req,c),d),True)
        action_counts[key]={s:np.bincount(c[:,i],minlength=len(ACTIONS)).tolist() for i,s in enumerate(RESOURCES)}
        forecast_scores[key]=score(p,c//len(MARGINS),d.y,keep,cost)
    # Compare the pre-selected global winner, even if it is not the proposed router.
    if winner['policy'].startswith('cost-router-'):
        win_key='D-full-'+winner['policy'].split('-')[-1]
    else:
        win_key='global-winner'
        record(win_key,base_alloc(winner),True)
    cis={}
    if args.phase=='final':
        pairs_ci=[('D-full-9','strongest-baseline'),('D-full-9','best-fixed'),
                  ('D-full-4','strongest-baseline'),(win_key,'strongest-baseline'),
                  ('D-full-9-matched-best-fixed','best-fixed'),
                  ('D-full-9-matched-strongest-baseline','strongest-baseline'),
                  ('D-full-9','A-fixed-9'),('B-margin-only-9','A-fixed-9'),
                  ('C-expert-only-9','A-fixed-9'),('D-full-9','B-margin-only-9'),
                  ('D-full-9','C-expert-only-9'),(f'cross-{other}-9','D-full-9')]
        for a,b in pairs_ci:
            cis[f'{a} vs {b}']=paired_bootstrap(stats[a],stats[b])
    report=dict(schema='final-evaluation-v1',commit=checkout_sha(),dataset=ds,dataset_id=DATASET_ID,
        phase=args.phase,day=day+1,router_sources=IDS,source_commit=REV,sources=lineage,
        coverage=d.audit,complete_samples=int(keep.sum()),selection=dict(best_fixed=fixed,
        strongest_baseline=strongest,global_winner=winner,ablation_anchor=anchor,fixed_actions=fixed_actions,
        selection_day=5,primary_weight=9),metrics=metrics,action_counts=action_counts,
        forecast_scores=forecast_scores,confidence_intervals=cis,
        matched_budget='actual baseline allocation per server/decision/resource; proportional redistribution, zero request equal split',
        interpretation='replay of observed usage, not measured SLA or counterfactual runtime demand')
    with tempfile.TemporaryDirectory() as tmp:
        for name,obj in [('final_eval_metrics',report),('final_eval_server_stats',stats)]:
            path=Path(tmp)/(name+'.json')
            path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')
            if not task.upload_artifact(name,artifact_object=str(path),wait_on_upload=True):
                raise RuntimeError('Artifact upload failure: '+name)
    for name,s in metrics.items():
        for resource,v in s['weighted_cost']['9'].items():
            if v is not None:task.get_logger().report_scalar('cost9/'+resource,name,iteration=0,value=v)
    print('FINAL_EVAL_PASS',args.phase,ds,flush=True)
    task.close()

if __name__=='__main__':main()
