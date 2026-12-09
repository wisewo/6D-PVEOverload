"""Submit two pinned evaluation jobs, then collect and verify their artifacts.
Run on the controller with existing ClearML credentials, not on a worker.
"""
import argparse,json,time
from pathlib import Path
from clearml import Task
from repo_smoke import checkout_sha

PROJECT='6D-PVEOverload/Experiments'
REPO='https://github.com/wisewo/6D-PVEOverload.git'
DATASET_ID='dc52fbf80e964b7da2097d73d233b757'
DATASETS=('alibaba','borg')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['submit','collect'])
    p.add_argument('--phase',default='validation',choices=['validation','final'])
    p.add_argument('--queue',default='lab-poc')
    p.add_argument('--approve-final',action='store_true')
    a=p.parse_args()
    path=Path(f'final_eval_{a.phase}_results.json')
    rev=checkout_sha()
    if a.action=='submit':
        if path.exists():raise RuntimeError('Result manifest already exists; use collect or archive it first')
        if a.phase=='final':
            if not a.approve_final:raise RuntimeError('Use --approve-final only after reviewing validation')
            prev=json.loads(Path('final_eval_validation_results.json').read_text(encoding='utf-8'))
            if prev['revision']!=rev or prev['dataset_id']!=DATASET_ID or prev['phase']!='validation' or len(prev['experiments'])!=2 or any(e['status']!='verified' for e in prev['experiments']):
                raise RuntimeError('Verified same-commit validation required')
            if prev['experiments'][0]['report']['selection']!=prev['experiments'][1]['report']['selection']:
                raise RuntimeError('Global selection mismatch')
        manifest=dict(revision=rev,dataset_id=DATASET_ID,phase=a.phase,experiments=[])
        for ds in DATASETS:
            name=f'final-eval-v1-{a.phase}-{ds}'
            task=Task.create(project_name=PROJECT,task_name=name,task_type=Task.TaskTypes.testing,
                repo=REPO,branch='final-evaluation-v1',commit=rev,script='final_eval_experiment.py',
                working_directory='.',requirements_file='requirements.txt',add_task_init_call=False)
            task.set_parameters({'Args/dataset':ds,'Args/phase':a.phase,
                'Args/approve_final':'yes' if a.phase=='final' else 'no'})
            # Explicit CLI argparse values are provided through ClearML Args overrides.
            entry=dict(dataset=ds,name=name,task_id=task.id,status='created')
            manifest['experiments'].append(entry)
            path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
            Task.enqueue(task,queue_name=a.queue)
            entry['status']='queued'
            path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
            print(name,task.id,flush=True)
    else:
        manifest=json.loads(path.read_text(encoding='utf-8'))
        if manifest['dataset_id']!=DATASET_ID or manifest['phase']!=a.phase:
            raise RuntimeError('Manifest mismatch')
        for e in manifest['experiments']:
            t=Task.get_task(task_id=e['task_id'])
            status=str(t.get_status()).split('.')[-1]
            e['status']=status
            if status in ('completed','published'):
                r=json.loads(Path(t.artifacts['final_eval_metrics'].get_local_copy()).read_text(encoding='utf-8'))
                if (r['schema'],r['commit'],r['dataset_id'],r['phase'],r['dataset'],r['day'])!=('final-evaluation-v1',manifest['revision'],DATASET_ID,a.phase,e['dataset'],5 if a.phase=='validation' else 6):
                    raise RuntimeError('Report provenance mismatch')
                if a.phase=='final' and not r['confidence_intervals']:raise RuntimeError('Missing final CI')
                stats=json.loads(Path(t.artifacts['final_eval_server_stats'].get_local_copy()).read_text(encoding='utf-8'))
                if not stats or 'D-full-9' not in stats:raise RuntimeError('Missing server statistics')
                Path(f'final_eval_{a.phase}_{e["dataset"]}_server_stats.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
                e.update(status='verified',report=r)
            print(e['name'],e['status'],flush=True)
            path.write_text(json.dumps(manifest,indent=2,allow_nan=False),encoding='utf-8')
        if len(manifest['experiments'])==2 and all(e['status']=='verified' for e in manifest['experiments']):
            if manifest['experiments'][0]['report']['selection']!=manifest['experiments'][1]['report']['selection']:
                raise RuntimeError('Global selection mismatch')
            print('FINAL_EVAL_COLLECTION_PASS',a.phase,flush=True)

if __name__=='__main__':main()
