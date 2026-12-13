import json
import pickle
import tempfile
import unittest
from pathlib import Path
import numpy as np
from forecasting.data_pipeline import (iter_sample_starts,training_stats,server_candidates,TaskWindowDataset,
                           ServerWindows,FEATURES,NWIN)


def starts(task,seg,win,real,chunk=13):
    return [(int(i),int(d)) for a,b in iter_sample_starts(np.asarray(task),np.asarray(seg),np.asarray(win),np.asarray(real,dtype=bool),chunk=chunk) for i,d in zip(a,b)]

class ContractTests(unittest.TestCase):
    def test_contiguous(self):
        n=35
        self.assertEqual(starts([0]*n,[0]*n,np.arange(n),[True]*n),[(i,0) for i in range(6)])
    def test_filled_history_only(self):
        real=np.ones(30,bool); real[4]=False
        self.assertEqual(starts([0]*30,[0]*30,np.arange(30),real),[(0,0)])
        real[26]=False
        self.assertEqual(starts([0]*30,[0]*30,np.arange(30),real),[])
    def test_no_gap_or_cross_task_segment(self):
        self.assertEqual(starts([0]*30,[0]*30,np.r_[np.arange(15),np.arange(16,31)],[True]*30),[])
        self.assertEqual(starts([0]*15+[1]*15,[0]*30,np.arange(30),[True]*30),[])
        self.assertEqual(starts([0]*30,[0]*15+[1]*15,np.arange(30),[True]*30),[])
    def test_target_same_day_input_can_cross(self):
        self.assertEqual(starts([0]*30,[0]*30,np.arange(261,291),[True]*30),[])
        self.assertEqual(starts([0]*30,[0]*30,np.arange(264,294),[True]*30),[(0,1)])
    def test_split_boundary(self):
        self.assertEqual(starts([0]*30,[0]*30,np.arange(840,870),[True]*30),[(0,3)])
    def test_reject_duplicate(self):
        with self.assertRaises(ValueError): starts([0]*30,[0]*30,np.r_[np.arange(29),28],[True]*30)
    def test_stats_exclude_future_and_fill(self):
        v=np.array([[1.,2.],[3.,4.],[100.,100.],[1000.,1000.]])
        s=training_stats(v,np.array([0,10,11,864]),np.array([True,True,False,True]))
        self.assertEqual(s['rows'],2); self.assertEqual(s['mean'],[2.,3.]); self.assertEqual(s['scale'],[1.,1.])
    def test_server_candidate_grid(self):
        mask=np.ones((1,NWIN),bool)
        a=server_candidates(mask)
        self.assertEqual(a['m1_train']['target6_history24'],259+283*2)
        self.assertEqual(a['m2_train']['target6_history24'],283)
        mask[0,864]=False
        b=server_candidates(mask)
        self.assertLess(b['m2_train']['target6_history24'],a['m2_train']['target6_history24'])
        self.assertEqual(b['val'],a['val'])
    def test_dataset_and_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); v=np.arange(35*4,dtype=np.float32).reshape(35,4)/200
            np.save(root/'values.npy',v); np.save(root/'window.npy',np.arange(35,dtype=np.int32)); np.save(root/'task_index.npy',np.zeros(35,dtype=np.int32))
            np.save(root/'samples_m1_train.npy',np.arange(6,dtype=np.int64))
            (root/'task_keys.json').write_text(json.dumps([['s','t']]))
            (root/'manifest.json').write_text(json.dumps({'schema':'v1.6-cache-1','dataset':'test','stats':{'mean':[0.1]*4,'scale':[0.2]*4}}))
            d=TaskWindowDataset(root,'m1_train',FEATURES,['cpu_mean','mem_mean'],normalize=True)
            x,y=d.batch([0,5]); self.assertEqual(x.shape,(2,24,4)); self.assertEqual(y.shape,(2,6,2))
            np.testing.assert_allclose(d.inverse_target(y[0]),v[24:30][:,[0,2]],atol=1e-6)
            self.assertEqual(d.key(5),('test','s','t',29))
            np.testing.assert_allclose(pickle.loads(pickle.dumps(d))[0][0],x[0])
            cap=TaskWindowDataset(root,'m1_train',['cpu_mean'],['cpu_mean'],max_samples=3)
            self.assertEqual(len(cap),3)
            (root/'server_ids.json').write_text(json.dumps(['s']))
            np.save(root/'server_values.npy',np.ones((1,NWIN,6),np.float32))
            np.save(root/'server_usable.npy',np.ones((1,NWIN),bool))
            sw=ServerWindows(root); self.assertEqual(sw.history('s',24)[0].shape,(24,6)); self.assertEqual(sw.reference_target('s',24)[0].shape,(6,6))
            # Windows keeps mmap files locked while these views are alive.
            del d, cap, sw

if __name__=='__main__': unittest.main()
