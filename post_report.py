"""Publish machine-readable trials, per-horizon seed statistics, plots and a verified backup."""
import csv
from collections import defaultdict
import io
import json
import os
from pathlib import Path
from statistics import mean, stdev
import tempfile
import zipfile

from collect_results import atomic_bytes, json_bytes
from data_pipeline import file_sha256
from hpo import canonical


def forecast_table(results):
    groups = defaultdict(dict)
    cohorts = {}
    for r in results:
        phase = r["study"] if r["study"] in ("A1","A2","A3","A4") else "B"
        population = (phase,r["dataset"],r["server"])
        fingerprint = (r["cohort"],r["count"],tuple(r["days"]))
        if cohorts.setdefault(population,fingerprint) != fingerprint:
            raise ValueError("Inconsistent cohort in paired evaluation")
        for target,m in r["metrics"].items():
            for metric in ("mae","rmse"):
                for horizon,v in enumerate([m[metric],*m[metric+"_by_horizon"]]):
                    key = (r["study"],r["source"],r["dataset"],r["server"],r["model"],r["history"],
                           ",".join(r["inputs"]),",".join(r["targets"]),r["cohort"],target,horizon,metric)
                    if r["seed"] in groups[key]:
                        raise ValueError("Duplicate seed result")
                    groups[key][r["seed"]] = v
    fields = ("study","source","dataset","server","model","history","inputs","targets","cohort","target","horizon","metric")
    rows=[]
    for key,vs in groups.items():
        rows.append(dict(zip(fields,key),n=len(vs),mean=mean(vs.values()),
                         sample_sd=stdev(vs.values()) if len(vs)>1 else None))
    return rows


def policy_tables(results):
    costs, routed = [], []
    for r in results:
        for policy,record in r["allocation"].items():
            for resource,m in record["metrics"].items():
                costs.append(dict(dataset=r["dataset"],seed=r["seed"],policy=policy,resource=resource,
                                  cost4=record["weighted_cost"]["4"][resource],cost9=record["weighted_cost"]["9"][resource],
                                  observed_slots=record["observed_task_slots"],**m))
        for policy,record in r["forecast"].items():
            for resource in ("cpu","mem"):
                routed.append(dict(dataset=r["dataset"],seed=r["seed"],policy=policy,resource=resource,**record[resource]))
    return costs,routed


def write_csv(path, rows):
    stream=io.StringIO(newline="")
    fields=list(dict.fromkeys(k for r in rows for k in r))
    writer=csv.DictWriter(stream,fieldnames=fields)
    writer.writeheader()
    for r in rows:
        writer.writerow({k:canonical(v) if isinstance(v,(list,dict)) else v for k,v in r.items()})
    atomic_bytes(path,stream.getvalue().encode("utf-8-sig"))


def charts(folder, summary, costs, analysis):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def finish(fig, path):
        fig.tight_layout()
        fig.savefig(folder/path,dpi=140)
        plt.close(fig)

    for ds in sorted({r["dataset"] for r in summary}):
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        for ax,target in zip(axes,("cpu_mean","mem_mean")):
            rows=[r for r in summary if (r["dataset"],r["study"],r["target"],r["metric"])==(ds,"A4",target,"mae") and r["horizon"]]
            for model in sorted({r["model"] for r in rows}):
                group=sorted((r for r in rows if r["model"]==model),key=lambda r:r["horizon"])
                ax.plot([r["horizon"] for r in group],[r["mean"] for r in group],label=model)
            ax.set(xlabel="Forecast horizon",ylabel="MAE (capacity fraction)",title=target)
        axes[-1].legend(fontsize=7)
        finish(fig,"forecast-"+ds+".png")
        rows=[r for r in costs if r["dataset"]==ds and r["cost9"] is not None]
        if rows:
            fig,ax=plt.subplots(figsize=(10,5))
            groups=defaultdict(list)
            for r in rows:
                groups[(r["policy"],r["resource"])].append(r["cost9"])
            labels=sorted({p for p,_ in groups})
            for pos,resource in enumerate(("cpu","mem")):
                ax.bar([i+.4*pos for i in range(len(labels))],
                       [mean(groups[p,resource]) if (p,resource) in groups else float("nan") for p in labels],
                       width=.4,label=resource)
            ax.set_xticks(range(len(labels)),labels,rotation=75,ha="right")
            ax.set(ylabel="Normalized weighted allocation cost (9:1)",title=ds)
            ax.legend()
            finish(fig,"allocation-"+ds+".png")
    for g in analysis["groups"]:
        ds,model=g["dataset"],g["model"]
        rows=[r for r in analysis["curves"] if (r["dataset"],r["model"])==(ds,model)]
        if not rows:
            continue
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        for ax,stage in zip(axes,("A2","A3")):
            series=defaultdict(list)
            for r in rows:
                if r["stage"]==stage:
                    series[(r["candidate"],r["seed"])].append(r)
            for points in series.values():
                tree="head" in points[0]
                ax.plot([p["head"]+1 if tree else p["step"] for p in points],
                        [p["best_round"] if tree else p["day3_mae"] for p in points],alpha=.75,
                        label=f"{points[0]['candidate']}/{points[0]['seed']}")
                ax.set(xlabel="Direct output" if tree else "Epoch",
                       ylabel="Best boosting round" if tree else "Day 3 MAE")
            ax.set_title(stage)
            if series:
                ax.legend(fontsize=5,ncol=2)
        finish(fig,f"hpo-{ds}-{model}.png")
        if model != "lightgbm":
            fig,axes=plt.subplots(1,2,figsize=(11,4))
            for ax,stage in zip(axes,("A2","A3")):
                series=defaultdict(list)
                for r in rows:
                    if r["stage"]==stage:
                        series[(r["candidate"],r["seed"])].append(r)
                for points in series.values():
                    ax.plot([p["step"] for p in points],[p["train_mse"] for p in points],alpha=.75)
                ax.set(title=stage,xlabel="Epoch",ylabel="Normalized training MSE")
            finish(fig,f"training-{ds}-{model}.png")


def publish(root, identity, analysis, forecasts, policies):
    final=root/"published"
    if not final.exists():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            out=Path(tmp)/"publish"
            out.mkdir()
            summary=forecast_table(forecasts)
            costs,routed=policy_tables(policies)
            atomic_bytes(out/"results.json",json_bytes(dict(identity=identity,hpo=analysis,forecasts=forecasts,
                                                            seed_summary=summary,policies=policies)))
            write_csv(out/"seed_summary.csv",summary)
            trials=[]
            for r in forecasts:
                for target,m in (r["metrics"] or {"":{}}).items():
                    trials.append(dict(**{k:v for k,v in r.items() if k not in ("metrics","trace")},target=target,**m))
            write_csv(out/"forecasts.csv",trials)
            write_csv(out/"allocation.csv",costs)
            write_csv(out/"routed_forecasts.csv",routed)
            write_csv(out/"learning_curves.csv",analysis["curves"])
            write_csv(out/"hpo_review.csv",[dict(dataset=g["dataset"],model=g["model"],decision=g["decision"],
                      reasons=g["reasons"],a2_model_rank=g.get("a2_model_rank"),a3_model_rank=g.get("a3_model_rank"),
                      **r) for g in analysis["groups"] for r in g["ranks"]])
            if analysis.get("paired_probes"):
                write_csv(out/"paired_budgets.csv",[dict(dataset=p["dataset"],model=p["model"],candidate=p["candidate"],
                          seed=p["seed"],limit=r["limit"],score=r["score"],training_seconds=r["training_seconds"],
                          extended_minus_reference_mae=p["extended_minus_reference_mae"])
                          for p in analysis["paired_probes"] for r in p["results"]])
            charts(out,summary,costs,analysis)
            lines=["# Post-A evaluation","",f"Source SHA `{identity['plan']['phase_a_sha']}`  ",
                   f"Evaluation SHA `{identity['revision']}`","","Day 5 is policy validation. Day 6 was previously used.",
                   "Horizon 0 in the CSV denotes the aggregate over six horizons. SD uses n−1 across seeds.",
                   "Historical A4 training time and peak GPU memory were not recorded.","",
                   "| Dataset | Model | Target | Day 5 MAE | Seed SD |",
                   "|---|---|---|---:|---:|"]
            for r in summary:
                if (r["study"],r["horizon"],r["metric"])==("A4",0,"mae"):
                    sd=r["sample_sd"]
                    lines.append(f"| {r['dataset']} | {r['model']} | {r['target']} | {r['mean']:.6g} | {format(sd,'.4g') if sd is not None else '—'} |")
            lines+=["","## HPO review",""]
            for g in analysis["groups"]:
                lines.append(f"- {g['dataset']} / {g['model']} — {g['decision']}. "+", ".join(g["reasons"]))
            lines+=["","## Allocation results","","| Dataset | Policy | Resource | Mean cost 9:1 |","|---|---|---|---:|"]
            grouped=defaultdict(list)
            for r in costs:
                if r["cost9"] is not None:
                    grouped[(r["dataset"],r["policy"],r["resource"])].append(r["cost9"])
            for (ds,p,res),vals in sorted(grouped.items()):
                lines.append(f"| {ds} | {p} | {res} | {mean(vals):.6g} |")
            for image in sorted(out.glob("*.png")):
                lines+=["",f"![{image.stem}]({image.name})"]
            atomic_bytes(out/"report.md",("\n".join(lines)+"\n").encode())
            atomic_bytes(out/"checksums.json",json_bytes({f.name:file_sha256(f) for f in out.iterdir()}))
            out.rename(final)
    for name, sha in json.loads((final/"checksums.json").read_bytes()).items():
        if file_sha256(final/name)!=sha:
            raise ValueError("Published output checksum mismatch")
    target=root/"backup.zip"
    if not target.exists():
        tmp=root/"backup.zip.tmp"
        with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
            for base in (final,root/"units"):
                for f in sorted(base.rglob("*")):
                    if f.is_file():
                        z.write(f,f.relative_to(root))
        with zipfile.ZipFile(tmp) as z:
            if z.testzip() is not None:
                raise ValueError("Invalid backup")
        os.replace(tmp,target)
    else:
        with zipfile.ZipFile(target) as z:
            if z.testzip() is not None:
                raise ValueError("Corrupt backup")
