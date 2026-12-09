#!/usr/bin/env python3
"""Read only Model 1 training examples; do not score the final test set."""
import argparse
from pathlib import Path
import numpy as np
from data_pipeline import TaskWindowDataset,ServerWindows,FEATURES,SPLITS

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--batch-size',type=int,default=64)
    a=p.parse_args()
    if a.batch_size<=0: p.error('batch size must be positive')
    d=TaskWindowDataset(a.cache,'m1_train',FEATURES,['cpu_mean','mem_mean'])
    x,y=d.batch(np.arange(min(len(d),a.batch_size)))
    assert x.shape[1:]==(24,4) and y.shape[1:]==(6,2)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    d1=TaskWindowDataset(a.cache,'m1_train',['cpu_mean'],['cpu_mean'],normalize=True)
    ux,uy=d1.batch([0]); assert ux.shape==(1,24,1) and uy.shape==(1,6,1)
    ds,s,t,w=d.key(0)
    server=ServerWindows(a.cache)
    h,mask=server.history(s,w)
    assert h.shape==(24,6) and mask.shape==(24,)
    print(f'{ds}: multivariate X={x.shape}, Y={y.shape}; univariate X={ux.shape}, Y={uy.shape}')
    for split in SPLITS: print(f'{split}: {d.manifest["task_samples"][split]:,} task samples')
    print(f'First key: {(ds,s,t,w)}')
    print(f'Server mask: {int(server.usable.sum()):,}/{server.usable.size:,} usable')
    print('DATA_SMOKE_PASS (no test-set scoring)')
