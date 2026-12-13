"""v1.6 experiment data contract: compact caches and indexed task samples.

Inputs are unscaled server-capacity ratios. Each sample uses 24 observed/filled
input windows and 6 consecutive real target windows in a single block day.
This module deliberately does not define a Model 2 target or allocation policy.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from typing import Sequence

import numpy as np

FEATURES = ('cpu_mean', 'cpu_max', 'mem_mean', 'mem_max')
SERVER_FEATURES = ('server_total_cpu', 'server_total_mem', 'background_cpu',
                   'background_mem', 'available_cpu', 'available_mem')
HISTORY, HORIZON, DAY, NWIN = 24, 6, 288, 1728
SPLITS = ('m1_train', 'm2_train', 'val', 'test')
DAY_SPLIT = np.array([0, 0, 0, 1, 2, 3], dtype=np.int8)
SEED = 20261209
# From the final local check logs, not from the old v1.4 files.
EXPECTED = {
    'alibaba': {'rows': (2623043, 1636, 172800, 172800), 'eligible': 1636,
                'task_days': [384299, 414693, 418311, 421562, 440787, 408298],
                'usable': 169548, 'server_history24': [61368, 25615, 23182, 17873]},
    'borg': {'rows': (12940682, 325222, 172800, 172800), 'eligible': 25175,
             'task_days': [1548312, 1901204, 1830517, 1820910, 1773848, 1763030],
             'usable': 152235, 'server_history24': [22762, 10405, 10119, 8902]},
}
# Use exact sum of the six daily status='ok' counts from the final Borg log.
EXPECTED['borg']['usable'] = sum([25731,26156,24782,24086,25461,26019])


def sql_path(path: Path) -> str:
    return "'" + str(path.resolve()).replace("'", "''") + "'"


def split_index(window):
    return DAY_SPLIT[np.asarray(window) // DAY]


def iter_sample_starts(task, segment, window, real, chunk=1_000_000):
    """Yield start-row indices and target day (0-based) in ascending order.

    Rows must be sorted by (task, segment, window), unique, and all input-usable.
    Verify order first: otherwise the endpoint test is not a proof of continuity.
    Task indices encode (server_id, task_id) and never cross datasets.
    """
    n = len(window)
    if not (len(task) == len(segment) == len(real) == n):
        raise ValueError('Mismatching array lengths')
    for lo in range(1, n, chunk):
        hi = min(n, lo + chunk)
        t0, t1 = task[lo-1:hi-1], task[lo:hi]
        s0, s1 = segment[lo-1:hi-1], segment[lo:hi]
        w0, w1 = window[lo-1:hi-1], window[lo:hi]
        if np.any((t1 < t0) | ((t1 == t0) & ((s1 < s0) | ((s1 == s0) & (w1 <= w0))))):
            raise ValueError('Rows are unsorted or contain duplicate keys within a segment')
    length = HISTORY + HORIZON
    for lo in range(0, max(0, n-length+1), chunk):
        hi = min(n-length+1, lo+chunk)
        end = slice(lo+length-1, hi+length-1)
        first = slice(lo, hi)
        target_start = window[lo+HISTORY:hi+HISTORY]
        target_end = window[end]
        ok = ((task[first] == task[end]) & (segment[first] == segment[end]) &
              (target_end-window[first] == length-1) &
              (target_start//DAY == target_end//DAY))
        for j in range(HISTORY, length):
            ok &= real[lo+j:hi+j]
        indices = np.flatnonzero(ok) + lo
        yield indices.astype(np.int64), (window[indices+HISTORY]//DAY).astype(np.int8)


def training_stats(values, window, real, chunk=250_000):
    """Fit on real, eligible task rows of block days 1–3 only (one row one vote)."""
    n = 0
    total = np.zeros(values.shape[1], dtype=np.float64)
    squares = total.copy()
    for lo in range(0, len(window), chunk):
        hi = min(lo+chunk, len(window))
        x = values[lo:hi][real[lo:hi] & (window[lo:hi] < 3*DAY)].astype(np.float64)
        n += len(x)
        total += x.sum(axis=0)
        squares += np.square(x).sum(axis=0)
    if n == 0:
        raise ValueError('No real Model 1 training observations')
    mean = total/n
    std = np.sqrt(np.maximum(0, squares/n - mean**2))
    # Constant channels are centered but not divided by zero.
    scale = np.where(std > 1e-8, std, 1.0)
    return {'rows': n, 'mean': mean.tolist(), 'std': std.tolist(), 'scale': scale.tolist()}


def server_candidates(usable: np.ndarray):
    """Count valid future targets with optional 24-window server history."""
    if usable.ndim != 2 or usable.shape[1] != NWIN:
        raise ValueError('Expected [server,1728] mask')
    ends = np.arange(HISTORY+HORIZON-1, NWIN)
    ends = ends[ends % DAY >= HORIZON-1]
    prefix = np.pad(usable.astype(np.int32).cumsum(axis=1), ((0,0),(1,0)))
    target = prefix[:,ends+1] - prefix[:,ends+1-HORIZON] == HORIZON
    history = prefix[:,ends+1] - prefix[:,ends+1-HISTORY-HORIZON] == HISTORY+HORIZON
    splits = split_index(ends)
    return {name: {'target6': int(target[:,splits == i].sum()),
                   'target6_history24': int(history[:,splits == i].sum()),
                   'servers_history24': int(history[:,splits == i].any(axis=1).sum())}
            for i,name in enumerate(SPLITS)}


def source_files(dataset: str, directory: Path):
    if dataset not in EXPECTED:
        raise ValueError(f'Unknown dataset: {dataset}')
    return {
        'tw': directory / f'{dataset}_task_window.parquet',
        'tm': directory / f'{dataset}_task_meta.parquet',
        'sw': directory / ('alibaba_server_window_checked.parquet' if dataset == 'alibaba' else 'borg_server_window.parquet'),
        'audit': directory / ('alibaba_server_audit_v15.parquet' if dataset == 'alibaba' else 'borg_server_audit.parquet'),
    }


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(4*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def prepare(dataset: str, source: Path, output: Path, *, threads=4, memory='3GB', strict=True):
    """Build a read-only cache atomically. Never modify input Parquet files."""
    import duckdb  # Only needed during cache preparation; numpy suffices for reading.
    source, output = Path(source), Path(output)
    files = source_files(dataset, source)
    for path in files.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    if output.exists():
        raise FileExistsError(f'{output} already exists; use a new cache path')
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=output.name+'.tmp-', dir=output.parent))
    con = duckdb.connect()
    try:
        con.execute(f'SET threads={int(threads)}')
        con.execute('SET memory_limit='+sql_path_literal(memory))
        con.execute('SET temp_directory='+sql_path(work/'duckdb_tmp'))
        for view,path in files.items():
            con.execute(f'CREATE VIEW {view} AS SELECT * FROM read_parquet({sql_path(path)})')
        expected = EXPECTED[dataset]
        counts = tuple(con.execute(f'SELECT COUNT(*) FROM {v}').fetchone()[0] for v in files)
        if strict and counts != expected['rows']:
            raise ValueError(f'Not the final v1.6 files: rows {counts}, expected {expected["rows"]}')
        for v,keys in [('tw','server_id,task_id,"window"'),('tm','server_id,task_id'),('sw','server_id,"window"'),('audit','server_id,"window"')]:
            n,k,bad = con.execute(f'''SELECT COUNT(*),COUNT(DISTINCT ({keys})),
                COUNT(*) FILTER(WHERE dataset IS NULL OR dataset<>{sql_path_literal(dataset)} OR server_id IS NULL) FROM {v}''').fetchone()
            if n != k or bad:
                raise ValueError(f'{v}: duplicate keys, null server, or incorrect dataset')
        if con.execute('''SELECT COUNT(*) FROM tw WHERE task_id IS NULL OR "window" IS NULL OR "window" NOT BETWEEN 0 AND 1727
          OR split IS DISTINCT FROM CASE WHEN "window"<864 THEN 'm1_train' WHEN "window"<1152 THEN 'm2_train' WHEN "window"<1440 THEN 'val' ELSE 'test' END''').fetchone()[0]:
            raise ValueError('Invalid task key, time range, or split')
        if con.execute('SELECT COUNT(*) FROM tm WHERE task_id IS NULL OR eligible IS NULL').fetchone()[0]:
            raise ValueError('Invalid task metadata')
        if con.execute('''SELECT COUNT(*) FROM tw LEFT JOIN tm USING(dataset,server_id,task_id) WHERE tm.task_id IS NULL''').fetchone()[0]:
            raise ValueError('Missing task metadata')
        if con.execute('''SELECT COUNT(*) FROM tw LEFT JOIN sw USING(dataset,server_id,"window") WHERE sw.server_id IS NULL''').fetchone()[0]:
            raise ValueError('Missing server grid entry for a task')
        badvalues = ' OR '.join(f'{f} IS NULL OR NOT isfinite({f}) OR {f} NOT BETWEEN 0 AND 1' for f in FEATURES)
        if con.execute(f'''SELECT COUNT(*) FROM tw WHERE valid IS NULL OR filled IS NULL OR
            (valid AND (filled OR coverage IS NULL OR coverage<0.8)) OR
            ((valid OR filled) AND (segment_id IS NULL OR {badvalues} OR cpu_max+1e-6<cpu_mean OR mem_max+1e-6<mem_mean))''').fetchone()[0]:
            raise ValueError('Invalid task observation flags or usable feature values')
        servers = [r[0] for r in con.execute('SELECT DISTINCT server_id FROM sw ORDER BY server_id').fetchall()]
        if strict and len(servers) != 100:
            raise ValueError(f'Expected 100 servers; found {len(servers)}')
        if con.execute('''SELECT COUNT(*) FROM (SELECT server_id FROM sw GROUP BY 1
          HAVING COUNT(*)<>1728 OR COUNT("window")<>1728 OR MIN("window")<>0 OR MAX("window")<>1727)''').fetchone()[0]:
            raise ValueError('Incomplete server grid')
        if con.execute('''SELECT COUNT(*) FROM sw LEFT JOIN audit USING(dataset,server_id,"window") WHERE audit.server_id IS NULL''').fetchone()[0]:
            raise ValueError('Missing server audit rows')
        con.execute('''CREATE TEMP TABLE task_index AS SELECT CAST(ROW_NUMBER() OVER (ORDER BY server_id,task_id)-1 AS INTEGER) AS task_index,
            dataset,server_id,task_id,first_window,last_window FROM tm WHERE eligible''')
        tasks = con.execute('SELECT COUNT(*) FROM task_index').fetchone()[0]
        if strict and tasks != expected['eligible']:
            raise ValueError(f'Expected {expected["eligible"]} eligible tasks, found {tasks}')
        con.execute(f'COPY (SELECT * FROM task_index ORDER BY task_index) TO {sql_path(work/"task_index.parquet")} (FORMAT PARQUET)')
        # The mapping is small and JSON makes runtime key lookup independent of DuckDB.
        keys = con.execute('SELECT server_id,task_id FROM task_index ORDER BY task_index').fetchall()
        (work/'task_keys.json').write_text(json.dumps(keys,ensure_ascii=False),encoding='utf-8')
        (work/'server_ids.json').write_text(json.dumps(servers,ensure_ascii=False),encoding='utf-8')
        con.execute('''CREATE TEMP VIEW usable_rows AS SELECT i.task_index, CAST(t.segment_id AS INTEGER) AS segment_id,
          CAST(t."window" AS INTEGER) AS win, t.valid AND NOT t.filled AS real,
          CAST(t.cpu_mean AS FLOAT) AS cpu_mean,CAST(t.cpu_max AS FLOAT) AS cpu_max,
          CAST(t.mem_mean AS FLOAT) AS mem_mean,CAST(t.mem_max AS FLOAT) AS mem_max
          FROM tw t JOIN task_index i USING(dataset,server_id,task_id) WHERE t.valid OR t.filled''')
        n = con.execute('SELECT COUNT(*) FROM usable_rows').fetchone()[0]
        if n < HISTORY+HORIZON:
            raise ValueError('No complete task samples possible')
        maps = {k: np.lib.format.open_memmap(work/(k+'.npy'),mode='w+',dtype=d,shape=shape)
                for k,d,shape in [('values',np.float32,(n,4)),('task_index',np.int32,(n,)),
                                  ('segment',np.int32,(n,)),('window',np.int32,(n,)),('real',np.bool_,(n,))]}
        print(f'{dataset}: caching {n:,} eligible input-usable rows',flush=True)
        cursor = con.execute('SELECT * FROM usable_rows ORDER BY task_index,segment_id,win')
        offset = 0
        # fetchmany is available even when PyArrow is unavailable. Bounded batches.
        while batch := cursor.fetchmany(100_000):
            a = np.asarray(batch, dtype=np.float64)
            end = offset+len(a)
            maps['task_index'][offset:end] = a[:,0]
            maps['segment'][offset:end] = a[:,1]
            maps['window'][offset:end] = a[:,2]
            maps['real'][offset:end] = a[:,3]
            maps['values'][offset:end] = a[:,4:8]
            if end//1_000_000 != offset//1_000_000:
                print(f'  {end:,}/{n:,} rows',flush=True)
            offset=end
        if offset != n:
            raise RuntimeError('Unexpected row count during cache write')
        day_counts=np.zeros(6,dtype=np.int64)
        split_parts={s:[] for s in SPLITS}
        for starts,days in iter_sample_starts(maps['task_index'],maps['segment'],maps['window'],maps['real']):
            day_counts += np.bincount(days,minlength=6)
            for i,s in enumerate(SPLITS):
                split_parts[s].append(starts[DAY_SPLIT[days]==i])
        counts_by_split={}
        for s,parts in split_parts.items():
            indices=np.concatenate(parts) if parts else np.empty(0,dtype=np.int64)
            np.save(work/f'samples_{s}.npy', indices,allow_pickle=False)
            counts_by_split[s]=len(indices)
        if strict and day_counts.tolist()!=expected['task_days']:
            raise ValueError(f'Sample count mismatch: {day_counts.tolist()} != {expected["task_days"]}')
        stats=training_stats(maps['values'],maps['window'],maps['real'])
        for a in maps.values(): a.flush()
        # On Windows, close all mmap handles before moving the cache directory.
        del a
        maps.clear()
        # Server arrays keep the masked grid. Do not derive a future decision feature.
        cols=','.join(f's.{c}' for c in SERVER_FEATURES)
        filled_check=' AND NOT COALESCE(s.background_filled,TRUE)' if dataset=='alibaba' else ''
        rows=con.execute(f'''SELECT s.server_id,s."window",{cols},
           COALESCE(a.status='ok'{filled_check},FALSE) AS audit_ok
           FROM sw s JOIN audit a USING(dataset,server_id,"window") ORDER BY s.server_id,s."window"''').fetchall()
        if len(rows)!=len(servers)*NWIN:
            raise ValueError('Unexpected server row count')
        if any(r[0]!=servers[i//NWIN] or r[1]!=i%NWIN for i,r in enumerate(rows)):
            raise ValueError('Invalid server ordering or time grid')
        vals=np.asarray([r[2:8] for r in rows],dtype=np.float32).reshape(len(servers),NWIN,6)
        audit_ok=np.asarray([r[8] for r in rows],dtype=bool).reshape(len(servers),NWIN)
        finite=np.isfinite(vals).all(axis=-1)
        ranges=((vals>=0)&(vals<=1+1e-6)).all(axis=-1)
        equation=(np.abs(vals[:,:,4:6]-np.maximum(0,1-vals[:,:,2:4]))<=1e-5).all(axis=-1)
        usable=audit_ok&finite&ranges&equation
        vals[~usable]=np.nan
        np.save(work/'server_values.npy',vals,allow_pickle=False)
        np.save(work/'server_usable.npy',usable,allow_pickle=False)
        candidates=server_candidates(usable)
        if strict and (int(usable.sum())!=expected['usable'] or [candidates[s]['target6_history24'] for s in SPLITS]!=expected['server_history24']):
            raise ValueError(f'Server mask mismatch: {int(usable.sum())} usable, {candidates}')
        manifest={'schema':'v1.6-cache-1','dataset':dataset,'features':FEATURES,'server_features':SERVER_FEATURES,
                  'history':HISTORY,'horizon':HORIZON,'rows':n,'eligible_tasks':tasks,'servers':len(servers),
                  'raw_counts':dict(zip(files,counts)),'task_samples_by_day':day_counts.tolist(),
                  'task_samples':counts_by_split,'server_usable':int(usable.sum()),'server_candidates':candidates,
                  'stats':stats,'stats_fit':'real eligible task rows in block days 1-3; unweighted, no filled rows',
                  'source_files':{k:{'name':p.name,'bytes':p.stat().st_size,'sha256':file_sha256(p)} for k,p in files.items()}}
        (work/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
        print(json.dumps({k:manifest[k] for k in ('dataset','task_samples_by_day','task_samples','server_usable','server_candidates')},indent=2),flush=True)
    except BaseException:
        con.close()
        shutil.rmtree(work,ignore_errors=True)
        raise
    else:
        con.close()
        shutil.rmtree(work/'duckdb_tmp',ignore_errors=True)
        work.rename(output)
        print(f'Cache ready: {output}',flush=True)
    return manifest


def sql_path_literal(value):
    return "'"+str(value).replace("'","''")+"'"


class TaskWindowDataset:
    """NumPy map-style dataset, also usable with torch.utils.data.DataLoader.

    Cache remains read-only. Explicit feature selection supports univariate and
    multivariate experiments. All arrays remain physical ratios unless requested.
    m2_train/val/test must not be used to fit Model 1 parameters or normalization.
    """
    def __init__(self, cache, split, input_features: Sequence[str], target_features: Sequence[str],
                 *, normalize=False, max_samples=None, seed=SEED):
        self.cache=Path(cache)
        self.manifest=json.loads((self.cache/'manifest.json').read_text(encoding='utf-8'))
        if self.manifest['schema']!='v1.6-cache-1' or split not in SPLITS:
            raise ValueError('Invalid cache or split')
        self.split=split
        self.normalize=bool(normalize)
        def columns(names):
            if not names or len(set(names))!=len(names): raise ValueError('Choose unique feature names')
            return np.asarray([FEATURES.index(name) for name in names],dtype=np.int64)
        self.x_cols=columns(input_features)
        self.y_cols=columns(target_features)
        self.max_samples=max_samples
        self.seed=seed
        if max_samples is not None and (split!='m1_train' or int(max_samples)<=0):
            raise ValueError('A positive sample cap may be applied to m1_train only')
        self._open()

    def _open(self):
        self.values=np.load(self.cache/'values.npy',mmap_mode='r')
        self.starts=np.load(self.cache/f'samples_{self.split}.npy',mmap_mode='r')
        self.windows=np.load(self.cache/'window.npy',mmap_mode='r')
        self.task_indices=np.load(self.cache/'task_index.npy',mmap_mode='r')
        self.keys=json.loads((self.cache/'task_keys.json').read_text(encoding='utf-8'))
        self.mean=np.asarray(self.manifest['stats']['mean'],dtype=np.float32)
        self.scale=np.asarray(self.manifest['stats']['scale'],dtype=np.float32)
        if self.max_samples is not None and len(self.starts)>self.max_samples:
            chosen=np.random.default_rng(self.seed).choice(len(self.starts),int(self.max_samples),replace=False)
            self.starts=self.starts[np.sort(chosen)]

    # Spawn-based Windows DataLoader workers reopen files, instead of pickling mmap contents.
    def __getstate__(self):
        return {k:v for k,v in self.__dict__.items() if k not in ('values','starts','windows','task_indices','keys','mean','scale')}

    def __setstate__(self,state):
        self.__dict__.update(state)
        self._open()

    def __len__(self): return len(self.starts)

    def batch(self, indices):
        starts=self.starts[np.asarray(indices,dtype=np.int64)]
        x=self.values[starts[:,None]+np.arange(HISTORY)][:,:,self.x_cols]
        y=self.values[starts[:,None]+np.arange(HISTORY,HISTORY+HORIZON)][:,:,self.y_cols]
        if self.normalize:
            x=(x-self.mean[self.x_cols])/self.scale[self.x_cols]
            y=(y-self.mean[self.y_cols])/self.scale[self.y_cols]
        return x,y

    def __getitem__(self,i):
        x,y=self.batch([i]); return x[0],y[0]

    def key(self,i):
        start=int(self.starts[i]); server,task=self.keys[int(self.task_indices[start])]
        return self.manifest['dataset'],server,task,int(self.windows[start+HISTORY])

    def inverse_target(self,y):
        return y*self.scale[self.y_cols]+self.mean[self.y_cols] if self.normalize else y


class ServerWindows:
    """Mask-aware server references for later Model 2 implementation.

    History and future references are separate. Never use reference_target as
    an input to an allocation decision.
    """
    def __init__(self, cache):
        root=Path(cache)
        self.ids=json.loads((root/'server_ids.json').read_text(encoding='utf-8'))
        self.lookup={s:i for i,s in enumerate(self.ids)}
        self.values=np.load(root/'server_values.npy',mmap_mode='r')
        self.usable=np.load(root/'server_usable.npy',mmap_mode='r')

    def history(self, server_id, target_start, length=HISTORY):
        if length<=0 or not length<=target_start<NWIN: raise ValueError('Invalid history range')
        s=self.lookup[server_id]; sl=slice(target_start-length,target_start)
        return self.values[s,sl],self.usable[s,sl]

    def reference_target(self,server_id,target_start):
        if not HISTORY<=target_start<=NWIN-HORIZON or target_start//DAY!=(target_start+HORIZON-1)//DAY:
            raise ValueError('Invalid target range')
        s=self.lookup[server_id]; sl=slice(target_start,target_start+HORIZON)
        return self.values[s,sl],self.usable[s,sl]
