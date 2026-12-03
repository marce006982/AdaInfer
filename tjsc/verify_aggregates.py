import json, pathlib, hashlib, collections, statistics
d=pathlib.Path(__file__).resolve().parent / "records"
roots={"Orin":d/"Orin_Verified","Thor":d/"Thor_Verified","RTX 5060 Ti":d/"RTX5060Ti"/"alfworld_queue_full_20261201"/"ccf_b_20261201"}
def load(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def lines(p):return [json.loads(x) for x in p.read_text(encoding="utf-8-sig").splitlines()]
def verify(root,manifest,base=None):
    base=base or root
    for row in (root/manifest).read_text().splitlines():
        expected,name=row.split(None,1)
        p=base/name.strip()
        assert p.is_file(),str(p)
        assert hashlib.sha256(p.read_bytes()).hexdigest()==expected,str(p)
    print("HASH_OK",root.name,manifest)
result={}
def quantile(v,q):return sorted(v)[__import__("math").ceil(len(v)*q)-1]
def audit_run_folder(folder):
    plan=load(folder/"plan.json"); summary=load(folder/"summary.json")
    assert len(plan)==len(summary)
    data={}
    for x,b in zip(summary,plan):
        for k in ["gap","scale","seed","pattern","policy"]:assert x[k]==b[k],(folder,k)
        name=f'{b["gap"]}_{b["scale"]}_{b["pattern"]}_{b["seed"]}_{b["policy"]}.jsonl'
        # Python float formatting from JSON matches original except Windows 1.0 vs 1.
        p=folder/name
        if not p.exists():raise RuntimeError(str(p))
        a=lines(p)
        assert len(a)==48==x["n"]
        assert [r["id"] for r in a]==[r["id"] for r in b["trace"]]
        assert all(bool(r["joint"])==(bool(r["correct"]) and bool(r["timely"])) for r in a)
        assert all(bool(r["timely"])==(r["completed_s"]<=r["arrived_s"]+r["deadline_s"]) for r in a)
        assert sum(r["joint"] for r in a)==x["joint"]
        data.setdefault(x["policy"],[]).extend(a)
    agg={}
    for p,a in data.items():
        agg[p]={"n":len(a),"joint":sum(r["joint"] for r in a),"correct":sum(r["correct"] for r in a),"timely":sum(r["timely"] for r in a),"large":sum(r["model"]=="4B" for r in a),"p95":quantile([r["response_s"] for r in a],.95),"service":sum(r["service_s"] for r in a),"queue":statistics.mean(r["queue_s"] for r in a),"controller_us":statistics.mean(r["controller_s"] for r in a)*1e6 if "controller_s" in a[0] else None,"mode":{m:{"n":sum(r["mode"]==m for r in a),"joint":sum(r["mode"]==m and r["joint"] for r in a),"correct":sum(r["mode"]==m and r["correct"] for r in a),"timely":sum(r["mode"]==m and r["timely"] for r in a)} for m in ("normal","recovery")}}
    groups={}
    for x in summary:
        k=(x["gap"],x["scale"],x["seed"]);groups.setdefault(k,{})[x["policy"]]=x["joint"]
    comparisons={}
    for p in agg:
        ds=[g["reserve"]-g[p] for g in groups.values()]
        comparisons[p]=dict(wins=sum(x>0 for x in ds),ties=sum(x==0 for x in ds),losses=sum(x<0 for x in ds),deltas=ds)
    cells={}
    for (g,s,seed),pol in groups.items():
        k=f"{g:.4f}/{s:.4f}"
        for p,v in pol.items():cells.setdefault(k,collections.Counter())[p]+=v
    return {"runs":len(summary),"aggregates":agg,"comparisons":comparisons,"cells":cells,"row_keys":list(a[0])}
for device,root in roots.items():
    tags=["pair1_live","pair2_live"] if device!="RTX 5060 Ti" else ["desktop_absolute","desktop_normalized"]
    result[device]={tag:audit_run_folder(root/tag) for tag in tags}
    print(device,[(k,v["runs"]) for k,v in result[device].items()])
    print("MAIN",json.dumps(result[device][tags[0]],ensure_ascii=True))
    print("SECOND",json.dumps(result[device][tags[1]]["aggregates"],ensure_ascii=True))
    if device=="Orin":
        v=load(root/"recovery_v2_20261201"/"summary.json")
        agg=collections.defaultdict(lambda:collections.Counter())
        for x in v:
            key=x["phase"]+"/"+x["start"]+"/"+x["policy"]
            agg[key].update(n=len(x["episodes"]),won=sum(e["won"] for e in x["episodes"]),requests=x["requests"],timely=x["timely"],large=x["large"],invalid=x["invalid"])
        result["closed_loop_v2"]=dict(agg)
        print("CLOSED",json.dumps(dict(agg)))
scan=load(d/"scan_summary.json")
stats={}
for policy in scan["rows"][0]["metrics"]:
    ds=[x["metrics"]["reserve"]["joint"]-x["metrics"][policy]["joint"] for x in scan["rows"]]
    stats[policy]={"wins":sum(x>0 for x in ds),"ties":sum(x==0 for x in ds),"losses":sum(x<0 for x in ds),"mean_delta":statistics.mean(ds),"min":min(ds),"max":max(ds)}
result["scan"]=stats
print("SCAN",json.dumps(stats))
assert json.loads(json.dumps(result)) == load(d/"manuscript_audit.json"), "Aggregate audit mismatch"
assert sum(x["runs"] for k,v in result.items() if k in roots for x in v.values())==272
print("AGGREGATES_MATCH 272 runs")
