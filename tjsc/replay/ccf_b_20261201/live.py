"""Matched online validation with existing open-loop producer and serial inference."""
from opportunity import *
import json,random,hashlib
from itertools import product
sys.path.insert(0,str(W.parent/"stability_independent_20261201"))
import independent_online as base
from online import infer
POLS=("all_small","fixed","slack","reserve","probability","h4","opportunity","observed_only")
cases={r["id"]:r for r in core.load(W.parent/"stability_independent_20261201"/"independent_cases.json")}
cal,_,samples=core.pilot()
def live_run(tag,profile,conditions,policies=POLS):
    folder=W/tag;folder.mkdir(exist_ok=True)
    def route(p,head,waiting,now,arrivals,prof):
        m,detail=select(p,head,waiting,now,arrivals,prof,core.DEADLINES)
        return m,detail
    base.select=route
    plan=[]
    for block,(gap,scale,pattern,seed) in enumerate(conditions):
        deadlines={m:d*scale for m,d in core.DEADLINES.items()}
        trace=core.make_trace(cases,pattern,seed,gap)
        for r in trace:r["deadline_s"]=deadlines[r["mode"]]
        order=list(policies); random.Random(seed+block).shuffle(order)
        for p in order:plan.append(dict(gap=gap,scale=scale,pattern=pattern,seed=seed,policy=p,trace=trace))
    core.save(folder/"plan.json",plan)
    records=[]
    original=core.DEADLINES.copy()
    try:
        for i,b in enumerate(plan):
            core.DEADLINES.update({m:d*b["scale"] for m,d in original.items()})
            path=folder/f'{b["gap"]}_{b["scale"]}_{b["pattern"]}_{b["seed"]}_{b["policy"]}.jsonl'
            if not path.exists():
                for m in core.MODELS:infer(m,16,"Choose 1. End with FINAL: 1.")
                print(tag,"RUN",i+1,len(plan),path.name,flush=True)
                base.run_online(path,b["trace"],cases,b["policy"],profile)
            rows=base.read_rows(path)
            assert len(rows)==len(cases)
            arrivals=[r["arrived_s"] for r in rows]
            for j,r in enumerate(rows):
                assert r["id"]==b["trace"][j]["id"]
                assert r["correct"]==(core.action(r["raw"],cases[r["id"]]["choices"]) in cases[r["id"]]["accepted"])
                assert r["timely"]==(r["completed_s"]<=r["arrived_s"]+r["deadline_s"])
                n=bisect_right(arrivals,r["decision_s"])
                assert n==r["seen_arrivals"]==j+r["queue_depth"]
                visible=[dict(x,due=x["arrived_s"]+x["deadline_s"]) for x in rows[j:n]]
                m,d=select(b["policy"],visible[0],visible[1:],r["decision_s"],arrivals[:n],profile,core.DEADLINES)
                assert m==r["model"] and d==r["reserve_budget_s"],(j,m,r["model"],d,r["reserve_budget_s"])
            rec={k:v for k,v in b.items() if k!="trace"}
            rec.update(core.metrics(rows));rec["by_mode"]={m:core.metrics([r for r in rows if r["mode"]==m]) for m in core.MODES}
            records.append(rec);core.save(folder/"summary.json",records)
    finally:core.DEADLINES.update(original)
    (folder/"complete.done").write_text(f"{len(records)} audited runs\n")
if __name__=="__main__":
    # Two original workloads and two development-selected positive cells; independent tasks and fresh arrival seeds.
    conditions=[(g,s,"burst",seed) for g,s in [(1.37,1.),(2.11,1.),(1.06,1.5),(1.37,1.25)] for seed in (2026120151,2026120152)]
    live_run("pair1_live",core.profiles(samples),conditions)
