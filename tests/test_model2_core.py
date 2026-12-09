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
print('MODEL2_CORE_SYNTHETIC_PASS')
