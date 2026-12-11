"""Paired cluster bootstrap of seed-mean micro MAE differences (capacity fractions)."""
import numpy as np
from study_plan import NATIVE_ON, NORM, PAIRS, PLAN, SEEDS
from collect_results import require


def holm(rows):
    valid=sorted((r for r in rows if r["p"] is not None),key=lambda r:r["p"])
    prev=0.
    for i,r in enumerate(valid):
        prev=max(prev,min(1.,r["p"]*(len(valid)-i)))
        r["p_holm"]=prev


class Paired:
    def __init__(self,arrays,metric="mae"):
        self.metric=metric
        require(len(arrays)==len(SEEDS),"Expected three aligned seeds")
        first=arrays[0]
        for a in arrays[1:]:
            for key in ("groups","counts","servers","models"):
                require(np.array_equal(first[key],a[key]),"Server, model or cohort ordering differs")
        self.groups=list(first["groups"])
        self.models=[tuple(m) for m in first["models"]]
        self.counts=first["counts"]
        sums=np.mean([a["sums"] for a in arrays],axis=0)
        present=self.counts[0]>0
        self.counts=self.counts[:,present]
        self.sums=sums[:,:,present]
        if metric=="rmse":
            self.squares=[a["squares"][:,:,present] for a in arrays]
        size=int(present.sum())
        rng=np.random.default_rng(162412)
        self.weights=rng.multinomial(size,np.full(size,1/size),size=PLAN["bootstrap"])
        self.cache={}

    def values(self,group):
        if group not in self.cache:
            i=self.groups.index(group)
            counts=self.counts[i]
            obs=self.sums[:,i].sum(1)/counts.sum()
            den=self.weights@counts
            sims=np.divide(self.weights@self.sums[:,i].T,den[:,None],
                           out=np.full((len(den),len(obs)),np.nan),where=den[:,None]>0)
            if self.metric=="rmse":
                # Take the square root within each seed and resample, then average seeds.
                obs=np.mean([np.sqrt(s[:,i].sum(1)/counts.sum()) for s in self.squares],axis=0)
                with np.errstate(divide="ignore",invalid="ignore"):
                    sims=sum(np.sqrt((self.weights@s[:,i].T)/den[:,None]) for s in self.squares)/len(self.squares)
            self.cache[group]=obs,sims,int(counts.sum()),int(np.count_nonzero(counts))
        return self.cache[group]

    def contrast(self,control,treatment,scope):
        obs,sims,n,s=self.values(scope)
        c=[self.models.index(k) for k in control]
        t=[self.models.index(k) for k in treatment]
        base=float(obs[c].mean())
        return float(obs[t].mean()-base),sims[:,t].mean(1)-sims[:,c].mean(1),base,n,s

    def row(self,ds,label,h,control,treatment,scope="all",other=None,margin=0.):
        row=dict(dataset=ds,metric=self.metric,comparison=label,hypothesis=h,scope=scope,interaction_reference=other,
                 control=" + ".join("/".join(k) for k in control),treatment=" + ".join("/".join(k) for k in treatment),
                 delta=None,relative_pct=None,low=None,high=None,p=None,p_holm=None,margin=margin,windows=0,servers=0)
        if scope not in self.groups or (other and other not in self.groups):
            return row
        delta,samples,base,n,s=self.contrast(control,treatment,scope)
        if other:
            d,b,_,n2,s2=self.contrast(control,treatment,other)
            delta-=d
            samples-=b
            n,s=min(n,n2),min(s,s2)
        row.update(delta=delta,windows=n,servers=s,relative_pct=None if other or base==0 else 100*delta/base)
        samples=samples[np.isfinite(samples)]
        if n<PLAN["minimum_windows"] or s<PLAN["minimum_servers"] or len(samples)<.95*PLAN["bootstrap"]:
            return row
        centered=samples-delta
        # Two-sided, centered bootstrap test of the boundary (zero or NI margin).
        p=(1+np.count_nonzero(np.abs(centered)>=abs(delta-margin)))/(len(samples)+1)
        lo,hi=np.quantile(samples,[.025,.975])
        row.update(low=float(lo),high=float(hi),p=float(p))
        return row


def comparisons(ds,arrays,metric="mae"):
    b=Paired(arrays,metric)
    rows=[]
    off=[(m,"norm_toggle" if m in NATIVE_ON else "native") for m in NORM]
    on=[(m,"native" if m in NATIVE_ON else "norm_toggle") for m in NORM]
    for k in ("all","volatility","level_gap"):
        rows.append(b.row(ds,"five_model_normalization","H1",off,on,
                    "all" if k=="all" else k+"/high",None if k=="all" else k+"/low"))
    for control,treatment in zip(off,on):
        for scope in b.groups:
            rows.append(b.row(ds,"normalization","",[control],[treatment],scope))
    primary={("patchtst","point_pool","patch_pool"):"H2",("itransformer","diagonal","native"):"H3",
             ("nlinear","absolute","native"):"H5"}
    for m,pairs in PAIRS.items():
        for c,t in pairs:
            for scope in b.groups:
                h=primary.get((m,c,t),"") if scope=="all" else ""
                rows.append(b.row(ds,"architecture",h,[(m,c)],[(m,t)],scope))
    rows.append(b.row(ds,"mixer_noninferiority","H4",[("transformer","native")],[("tsmixer","native")],
                      margin=PLAN["noninferiority_mae"]))
    rows.append(b.row(ds,"model_by_volatility","H6",[("lstm","native")],[("patchtst","native")],
                      "volatility/high","volatility/low"))
    if metric!="mae":
        rows=[r for r in rows if r["comparison"] in ("normalization","architecture")]
        for r in rows:
            r["hypothesis"]=""
    return rows


def read_comparisons(ds,paths):
    import io
    import zipfile
    arrays=[]
    for path in paths:
        with zipfile.ZipFile(path) as z, np.load(io.BytesIO(z.read("servers.npz")),allow_pickle=False) as src:
            arrays.append({k:src[k] for k in src.files})
    return comparisons(ds,arrays)+comparisons(ds,arrays,"rmse")


def verdict(rows):
    if not rows or any(r["low"] is None for r in rows):
        return "판단 보류"
    def direction(r):
        if r["p_holm"] is None or r["p_holm"]>=.05:
            return 0
        if r["high"]<r["margin"]:
            return -1
        if r["low"]>r["margin"]:
            return 1
        return 0
    signs=[direction(r) for r in rows]
    if rows[0]["hypothesis"]=="H6":
        return "지지" if signs[0] else "판단 보류"
    if 1 in signs:
        return "기각"
    return "지지" if all(s==-1 for s in signs) else "판단 보류"
