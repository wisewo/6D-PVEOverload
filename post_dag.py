"""Pure post-A graph. Node identities are independent of retries and submission order."""
from collections import Counter, defaultdict
from graphlib import TopologicalSorter

from collect_results import require
from hpo import LEARNED, digest, load_config
from post_forecast import BASELINES, PAIR, variants

DOMAINS = ("alibaba", "borg")
FIRST = {"selection": "first"}


def placement(model):
    return "cpu" if model in (*BASELINES, "lightgbm") else "cuda"


def supported(model, variant):
    if variant["study"] != "input_features":
        return True
    if model in ("dlinear", "nlinear", "patchtst"):
        return False
    return model not in ("tsmixer", "itransformer") or set(PAIR) <= set(variant["inputs"])


def build_graph(plan, catalogs=None, probes=()):
    nodes = {}
    def add(kind, device, deps=(), **args):
        node = dict(kind=kind, device=device, deps=list(deps), args=args)
        key = kind + "-" + digest(node)[:24]
        require(nodes.setdefault(key, node) == node, "Node identity collision")
        return key

    seeds = load_config()["stages"]["A4"]["seeds"]
    b, c = plan["phase_b"], plan["phase_c"]
    for ds in DOMAINS:
        other = next(d for d in DOMAINS if d != ds)
        for stage in ("A1","A2","A3","A4"):
            add("baseline","cpu", dataset=ds, stage=stage)
        for model in LEARNED:
            for seed in seeds:
                add("a4_score",placement(model),dataset=ds,model=model,seed=seed)

        selection = b["local_servers"]
        selection = selection[ds] if isinstance(selection,dict) else selection
        catalog = []
        if selection == "all":
            catalog.append(add("catalog","cpu",dataset=ds))
            servers = (catalogs or {}).get(ds, [])
        elif selection == "first":
            servers = [FIRST]
        else:
            require(isinstance(selection,list) and selection and len(set(selection))==len(selection),
                    "Invalid local server selection")
            servers = selection
        for model in b["models"]:
            dev = placement(model)
            for seed in b["seeds"]:
                for v in variants(plan,ds,servers):
                    if not supported(model,v):
                        continue
                    args = dict(dataset=ds,model=model,seed=seed,variant=v)
                    if v["study"] == "global":
                        tests = [(ds,None,"global"),(other,None,"cross_domain")]
                        tests.extend((ds,s,"global_on_local") for s in servers)
                        fit = []
                    else:
                        fit = [add("b_fit",dev,catalog if v["server"] is not None else [],**args)]
                        tests = [(target,v["server"],v["study"]) for target in v["sources"]]
                    for target,server,label in tests:
                        deps = fit or (catalog if server is not None else [])
                        add("b_score",dev,deps,**args,target=target,server=server,study=label)

        for seed in c["seeds"]:
            inputs = {}
            for day in (4,5):
                inputs[day] = [add("c_predict",placement(m),dataset=ds,model=m,
                                   seed=None if m in BASELINES else seed,day=day) for m in c["experts"]]
            for family in ("router","allocation"):
                fit = add("c_fit","cpu",inputs[4],dataset=ds,seed=seed,family=family)
                add("c_replay","cpu",[fit,*inputs[5]],dataset=ds,seed=seed,family=family)
    for j in probes:
        add("probe",placement(j["model"]),**{k:j[k] for k in ("dataset","model","seed","candidate")})
    validate_graph(nodes)
    return nodes


def validate_graph(graph):
    require(all(len(set(n["deps"])) == len(n["deps"]) and set(n["deps"]) <= graph.keys()
                for n in graph.values()), "Duplicate or unknown dependency")
    return list(TopologicalSorter({k:n["deps"] for k,n in graph.items()}).static_order())


def inventory(graph):
    counts = defaultdict(Counter)
    studies = defaultdict(Counter)
    for n in graph.values():
        counts[n["kind"]][n["device"]] += 1
        a = n["args"]
        if n["kind"] in ("b_fit","b_score"):
            studies[a.get("study",a["variant"]["study"])][n["kind"]] += 1
    return dict(phase_b_by_study=dict(studies),total=len(graph), by_kind=dict(counts),
                by_device=Counter(n["device"] for n in graph.values()),
                initially_ready=sum(not n["deps"] for n in graph.values()))


def source_bindings(reports, analysis, plan):
    anchors, cohorts, probes = {}, {}, {}
    flagged = {(g["dataset"],g["model"]) for g in analysis["groups"] if g["reasons"]}
    for r in reports:
        j = r["job"]
        ds,stage = j["dataset"],j["stage"]
        if stage == "A4":
            anchors[ds,j["model"],j["seed"]] = dict(job=j,task_id=r["task_id"],sha256=r["forecast_sha256"])
        else:
            record = dict(val_cap=j["val_cap"],sample_seed=j["sample_seed"],audit=r["audit"]["validation"])
            require(cohorts.setdefault((ds,stage),record)==record, "Baseline cohort differs")
        if stage=="A3" and plan["hpo_review"]["run_paired_probe"] and (ds,j["model"]) in flagged:
            probes[ds,j["model"],j["seed"],j["candidate"]] = j
    return anchors,cohorts,probes


def binding(node, sources):
    anchors,cohorts,probes = sources
    a = node["args"]
    kind, ds = node["kind"],a["dataset"]
    if "anchor" in a:
        return dict(anchor=a["anchor"])
    if kind=="baseline" and a["stage"]!="A4":
        return dict(cohort=cohorts[ds,a["stage"]])
    if kind=="probe":
        return dict(job=probes[ds,a["model"],a["seed"],a["candidate"]])
    if kind in ("a4_score","b_fit","b_score","c_predict","bc_pool","bc_local") and a["model"] not in BASELINES:
        return dict(anchor=anchors[ds,a["model"],a["seed"]])
    return {}
