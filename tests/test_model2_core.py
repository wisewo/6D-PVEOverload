import numpy as np
from model2_core import *

def sample(missing=False):
    t=4*DAY-F
    w=np.r_[np.arange(t-H,t+F),np.arange(t-H,t+F)]
    k=np.repeat([0,1],H+F)
    s=np.zeros(len(w),int)
    real=np.ones(len(w),bool)
    v=np.repeat([[.2,.2,.1,.1]],len(w),0)
    v[H:H+F,0]=.4
    if missing: real[H:H+F]=False
    server=np.zeros((1,NWIN,6))
    server[0,:,0:2]=[.5,.3]
    server[0,:,2:4]=[.1,.1]
    server[0,:,4:6]=[.9,.9]
    server[0,t:t+F,0]=.7
    u=np.ones((1,NWIN),bool)
    return decisions(v,k,s,w,real,np.array([0,0]),server,u,3)

a,b=sample(),sample(True)
assert len(a.last)==len(b.last)==2 and np.array_equal(a.last,b.last)
assert a.observed.sum()==12 and b.observed.sum()==6
assert np.allclose(a.capacity,[[.9,.9]]) and np.array_equal(a.capacity,b.capacity)
assert np.allclose(project(np.ones((2,2)),a),[[.45,.45],[.45,.45]])
r=evaluate(project(a.current,a),a)
assert np.isclose(r['metrics']['cpu']['shortage'],.1)
assert r['audited_future_server_slots']==6 and evaluate(project(b.current,b),b)['audited_future_server_slots']==0
x=features(np.ones((2,8)),np.ones((2,6,2)),a)
assert x.shape==(2,25)
models=fit_quantiles(x,a,threads=1)
assert len(models)==2 and np.isfinite(models[0].predict(x)).all()

# Validate the actual forecast adapter and all policy input shapes on CPU.
# No checkpoint downloads or real-data access are needed.
import torch
from model2_pilot import forecast
from model1 import build_model
torch.manual_seed(20261209)
torch.set_num_threads(1)
v=np.repeat([[.2,.2,.1,.1]],2*(H+F),0).astype(np.float32)
nets={m:(build_model(m,2,2).eval(),torch.zeros(2),torch.ones(2))
      for m in ('lstm','transformer')}
summary,preds=forecast(v,a,nets,torch.device('cpu'))
assert summary.shape==(2,8)
assert set(preds)=={'persistence','moving_average','lstm','transformer','hybrid'}
assert all(p.shape==(2,F,2) and np.isfinite(p).all() for p in preds.values())
assert np.allclose(preds['persistence'],[.2,.1])
assert np.allclose(preds['moving_average'],[.2,.1])
assert np.allclose(preds['hybrid'][:,:,0],preds['lstm'][:,:,0])
assert np.allclose(preds['hybrid'][:,:,1],preds['persistence'][:,:,1])
for p in preds.values():
    score=evaluate(project(p.max(1),a),a)
    assert score['observed_task_slots']==12
print('MODEL2_CORE_SYNTHETIC_PASS')
