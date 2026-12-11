"""Assemble verified CPU-worker summaries and preserve the full lineage."""
import csv
import io
import json
import os
import shutil
import tempfile
import zipfile
from contextlib import ExitStack
from pathlib import Path
from statistics import mean,stdev

import numpy as np

from ax_statistics import comparisons,holm,verdict
from collect_results import atomic_bytes,json_bytes,require
from data_pipeline import file_sha256
from study_plan import DOMAINS,NATIVE_ON,NORM,PAIRS,SEEDS
from post_report import write_csv


def merge_seed_tables(paths,emit):
    with ExitStack() as stack:
        readers=[]
        for p in paths:
            arc=stack.enter_context(zipfile.ZipFile(p))
            f=stack.enter_context(io.TextIOWrapper(arc.open("performance.csv"),encoding="utf-8"))
            readers.append(csv.DictReader(f))
        baselines={}
        # Input rows sorted by model. Persistence may follow other models alphabetically.
        with zipfile.ZipFile(paths[0]) as z, io.TextIOWrapper(z.open("performance.csv"),encoding="utf-8") as raw:
            for r in csv.DictReader(raw):
                if r["model"]=="persistence":
                    key=tuple(r[k] for k in ("stratum","aggregation","resource","horizon"))
                    baselines[key]=[float(r[k]) for k in ("mae","rmse")]
        for rows in zip(*readers,strict=True):
            fixed={k:v for k,v in rows[0].items() if k not in
                   ("seed","mae","rmse","best_frequency","oracle_mae")}
            require(all(all(r[k]==v for k,v in fixed.items()) for r in rows) and
                    [int(r["seed"]) for r in rows]==list(SEEDS),"Seed cohort mismatch in report")
            key=tuple(fixed[k] for k in ("stratum","aggregation","resource","horizon"))
            for r in rows:
                data=dict(fixed,seed=r["seed"],mae=float(r["mae"]),rmse=float(r["rmse"]),
                          best_frequency=r["best_frequency"],oracle_mae=r["oracle_mae"])
                emit(enrich(data,baselines[key]))
            data=dict(fixed,seed="mean")
            for k in ("mae","rmse","best_frequency","oracle_mae"):
                v=[float(r[k]) for r in rows if r[k]!=""]
                data[k]=mean(v) if v else None
                data[k+"_seed_sd"]=stdev(v) if len(v)>1 else None
            emit(enrich(data,baselines[key]))


def enrich(data,base):
    for field,b in zip(("mae","rmse"),base):
        data[field+"_vs_persistence_pct"]=100*(b-data[field])/b if b else None
    o=data["oracle_mae"]
    data["oracle_gap"]=data["mae"]-float(o) if o not in (None,"") else None
    return data


def learning_curves(root,graph,results,refs):
    curves={}
    for k,node in graph.items():
        if node["kind"]=="ax_train":
            a=node["args"]
            curves[a["dataset"],a["model"],a["variant"],a["seed"]]=results[k]["trace"]
    if refs:
        from hpo import job_key
        plus=root.parent.parent/"plus"
        source=Path(json.loads((plus/"checkpoint_manifest.json").read_bytes())["source"])
        refits={}
        for f in (plus/"A+3"/"units").glob("*/result.json"):
            r=json.loads(f.read_bytes())
            refits[r["task_id"]]=r
        for ref in refs:
            j=ref["job"]
            if j["model"]=="lightgbm":
                continue
            r=(json.loads((source/"jobs"/job_key(j)/"metrics.json").read_bytes()) if ref["origin"]=="A4"
               else refits[ref["task_id"]])
            require(r["identity"]==ref["identity"] and r["forecast_sha256"]==ref["sha256"]
                    and r["job"]==j and len(r["trace"])==ref["steps"][0],"Training curve lineage differs")
            curves[j["dataset"],j["model"],"native",j["seed"]]=r["trace"]
    return curves


def publish(out,root,graph,results,meta,bc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out.mkdir(parents=True,exist_ok=True)
    (out/"figures").mkdir(exist_ok=True)
    shutil.copyfile(Path(__file__).with_name("MODEL_SELECTION_RATIONALE.md"),out/"MODEL_SELECTION_RATIONALE.md")
    statistical,chars,norm,arch=[],[],[],[]
    feature_reports=[]
    type_metrics=[]
    curves=learning_curves(root,graph,results,meta.get("checkpoints",[]))
    with (out/"workload_model_performance.csv").open("w",encoding="utf-8",newline="") as f:
        fields=("dataset model variant stratum aggregation resource horizon windows tasks servers seed mae rmse "
                "best_frequency oracle_mae mae_seed_sd rmse_seed_sd best_frequency_seed_sd oracle_mae_seed_sd "
                "mae_vs_persistence_pct rmse_vs_persistence_pct oracle_gap").split()
        writer=csv.DictWriter(f,fields)
        writer.writeheader()
        for ds in DOMAINS:
            paths={}
            costs={}
            for k,node in graph.items():
                a=node["args"]
                if a["dataset"]!=ds:
                    continue
                r=results[k]
                if node["kind"]=="ax_compare":
                    statistical.extend(r["rows"])
                if node["kind"]=="ax_analysis":
                    paths[a["seed"]]=root/"units"/k/"tables.zip"
                if node["kind"]=="ax_predict":
                    cost=dict(r)
                    trace=curves.get((ds,a["model"],a["variant"],a["seed"]))
                    if trace:
                        loss=[step["train_mse"] for step in trace]
                        cost.update(epochs=len(loss),initial_train_mse=loss[0],final_train_mse=loss[-1],
                                    last_epoch_mse_change=loss[-1]-loss[-2] if len(loss)>1 else None)
                    costs[a["model"],a["variant"],a["seed"]]=cost
                if node["kind"]=="ax_features":
                    feature_reports.append(r)
                    for feature,counts in r["counts"].items():
                        for i,count in enumerate(counts):
                            bounds=r["rules"]["bounds"].get(feature)
                            moments=r["moments"].get(feature)
                            avg=moments[1]/moments[0] if moments and moments[0] else None
                            sd=(max(0,moments[2]/moments[0]-avg**2)**.5) if avg is not None else None
                            from ax_features import TYPES
                            label=TYPES[i] if feature=="type" else ("low","middle","high","undefined")[i]
                            chars.append(dict(dataset=ds,feature=feature,bin=i,label=label,windows=count,fit_days="1-3",
                                              bounds=json.dumps(bounds),valid_mean=avg,valid_sd=sd))
            def emit(row):
                writer.writerow(row)
                if (row["seed"]=="mean" and row["stratum"].startswith("type/") and row["aggregation"]=="micro"
                    and row["variant"]=="native" and row["resource"]=="both" and row["horizon"]=="0"):
                    type_metrics.append(row)
                if (row["aggregation"],row["stratum"],row["resource"],row["horizon"])!=("micro","all","both","0"):
                    return
                m,v=row["model"],row["variant"]
                data=dict(row)
                for field in ("training_seconds","training_peak_gpu_bytes","inference_seconds",
                              "inference_peak_gpu_bytes","updates","torch_parameters","tree_leaf_values","epochs",
                              "initial_train_mse","final_train_mse","last_epoch_mse_change"):
                    vals=[costs[m,v,s][field] for s in SEEDS if (m,v,s) in costs and
                          costs[m,v,s].get(field) is not None]
                    rec=costs.get((m,v,int(row["seed"]))) if row["seed"]!="mean" else None
                    data[field]=rec.get(field) if rec else mean(vals) if vals else None
                if m in NORM and v in ("native","norm_toggle"):
                    norm.append(dict(data,on=(m in NATIVE_ON)==(v=="native")))
                if any(v in pair for pair in PAIRS.get(m,[])):
                    arch.append(data)
            ordered=[paths[s] for s in SEEDS]
            merge_seed_tables(ordered,emit)
            require(any(r["dataset"]==ds and r["hypothesis"]=="H1" for r in statistical),
                    "Missing verified worker-side statistical analysis")
    holm([r for r in statistical if r["hypothesis"]])
    holm([r for r in statistical if not r["hypothesis"]])
    for name,rows in (("workload_characteristics",chars),("architecture_ablation",arch),
                      ("normalization_ablation",norm),("statistical_comparison",statistical)):
        write_csv(out/(name+".csv"),rows)
    lines=["# 가설별 검증 결과","","차이는 처리군 MAE에서 대조군 MAE를 뺀 용량 분율이다.",
           "","| 데이터셋 | 가설 | 판정 | 비교 및 구간 | 효과 | 서버 bootstrap 95% CI | Holm p |",
           "|---|---|---|---|---:|---|---:|"]
    def fmt(x):
        return "—" if x is None else f"{x:.5g}"
    for ds in DOMAINS:
        for i in range(1,7):
            selected=[r for r in statistical if r["dataset"]==ds and r["hypothesis"]==f"H{i}"]
            status=verdict(selected)
            for r in selected:
                lines.append(f"| {ds} | H{i} | {status} | {r['comparison']} {r['scope']} | {fmt(r['delta'])} | "
                             f"{fmt(r['low'])} ~ {fmt(r['high'])} | {fmt(r['p_holm'])} |")
    (out/"HYPOTHESIS_RESULTS.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    lines=["# 워크로드 분석","","유형은 각 데이터셋 Day 1–3 입력 창 분포에서 정했다. 유형 규칙은 겹칠 때 "
           "양쪽이 계속 0인 비활성형, 간헐형, 급변형, 추세형, 반복형, 안정형 순서로 적용한다. "
           "간헐형은 한 자원 이상에서 0과 양수 사이 전환이 발생하고 그 빈도가 학습 상위 구간에 들어간 창이다. 반복 점수는 3·6·12시점 양의 자기상관이다. "
           "교차상관의 양의 lag는 CPU가 메모리보다 먼저 관측됨을 뜻한다. 상수 입력의 상관은 미정이다.",
           "","| 데이터셋 | 유형 | Day 5 창 |","|---|---|---:|"]
    from ax_features import TYPES
    for r in feature_reports:
        for k,n in zip(TYPES,r["counts"]["type"]):
            lines.append(f"| {r['dataset']} | {k} | {n} |")
        lines+=["",f"{r['dataset']} 학습 Task 간 분포 (각 Task 동일 가중치)","",json.dumps(r["task_statistics"],
                  ensure_ascii=False),"",f"학습 경계와 표본 해시: `{json.dumps(r['rules'],ensure_ascii=False)}`",""]
    lines+=["","| 도메인 | 유형 | 서버 | 창 | 전문가 | MAE | 최적 빈도 | Oracle 여지 |",
            "|---|---|---:|---:|---|---:|---:|---:|"]
    for r in type_metrics:
        lines.append(f"| {r['dataset']} | {r['stratum']} | {r['servers']} | {r['windows']} | {r['model']} | "
                     f"{r['mae']:.5g} | {r['best_frequency']:.1%} | {r['oracle_gap']:.5g} |")
    lines+=["","유형별·연속 특성별 성능과 동률을 분할한 창별 최적 빈도는 workload_model_performance.csv에 있다. "
            "Oracle은 정답을 본 뒤 11개 기본 전문가 중 창별 최소 MAE를 선택한 사후 상한이다. "
            "비율의 기준 오차가 0이면 해당 칸은 비어 있다."]
    (out/"WORKLOAD_ANALYSIS.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    fig,ax=plt.subplots(figsize=(8,4))
    for ds in DOMAINS:
        sel=[r for r in statistical if r["dataset"]==ds and r["comparison"]=="normalization" and r["scope"]=="all" and r["metric"]=="mae"]
        ax.plot([r["control"].split("/")[0] for r in sel],[r["delta"] for r in sel],"o-",label=ds)
    ax.axhline(0,color="0.45",lw=1)
    ax.set_ylabel("Window normalization ON minus OFF (MAE)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out/"figures"/"normalization.png",dpi=150)
    plt.close(fig)
    text="# Ablation 결과\n\n"+ "\n".join(lines for lines in (
        f"A+ 학습 {meta['plus_jobs']}건, A-X {len(graph)}개 노드, A4 재사용 {meta['a4_reused']}개.",
        "고정 예산에서의 결과이며 seed 변동은 표본 표준편차(ddof=1)로 표시한다. "
        "파라미터 수와 시간·메모리는 두 ablation CSV에 있다. 과거 A4 시간과 메모리 미기록 값은 빈칸이다. "
        "A+ 재학습 시간에는 데이터 준비와 체크포인트 검증이 포함된다. A-X 학습 시간에는 최적화와 입력 staging이 포함된다. "
        "추론 시간은 전송·모델·CPU 반환을 동기화해 측정한다. Worker별 GPU와 패키지 정보는 manifest에 있다.",
        "두 ablation CSV의 initial_train_mse, final_train_mse, last_epoch_mse_change는 고정 예산 안에서의 "
        "최적화 경과를 나타낸다. 마지막 MSE가 감소하더라도 추가 epoch의 Day 5 이득은 여기서 추정할 수 없다.",
        "Patch 공통 head도 토큰 수, 위치 임베딩, FLOP와 수용영역은 다르다. "
        "채널 결합 대조는 동일한 개수의 활성 계수를 갖지만 비선형 기저의 입력이 다르다. "
        "TSMixer time-only의 공동 LayerNorm은 변수 정보를 전달한다. "
        "서버 bootstrap은 두 도메인 내부 불확실성만 나타내며 새로운 날짜나 시스템에 대한 보장은 없다.",
        "전체 결과 및 반대 방향의 결과는 [가설별 결과](HYPOTHESIS_RESULTS.md)와 [통계 비교](statistical_comparison.csv)에 있다.",
        f"승인 대기 중인 B는 {bc['phase_b']}건(기존 대비 {bc['delta_b']:+d}), C는 {bc['phase_c']}건({bc['delta_c']:+d})이다. "
        "A+ 확정 전문가 11종을 사용하며 B·C 승인 해시와 세부 작업 수는 [후속 계획](phase_bc_plan.json)에 있다."))+"\n"
    text+="\n| 도메인 | 대조군 → 처리군 | ΔMAE | 95% CI | 상대 변화 |\n|---|---|---:|---|---:|\n"
    for r in statistical:
        if r["metric"]=="mae" and r["scope"]=="all" and r["comparison"] in ("normalization","architecture"):
            text+=f"| {r['dataset']} | {r['control']} → {r['treatment']} | {fmt(r['delta'])} | {fmt(r['low'])} ~ {fmt(r['high'])} | {fmt(r['relative_pct'])}% |\n"
    (out/"ABLATION_REPORT.md").write_text(text,encoding="utf-8")
    with (out/"MODEL_SELECTION_RATIONALE.md").open("a",encoding="utf-8") as f:
        f.write("\n## 실험 후 근거\n\n[가설별 판정과 효과 크기](HYPOTHESIS_RESULTS.md) 및 [유형별 분석](WORKLOAD_ANALYSIS.md)을 참조한다.\n")
    atomic_bytes(out/"phase_bc_plan.json",json_bytes(bc))
    meta["files"]={p.relative_to(out).as_posix():file_sha256(p) for p in out.rglob("*")
                   if p.is_file() and p.name!="experiment_manifest.json"}
    atomic_bytes(out/"experiment_manifest.json",json_bytes(meta))
