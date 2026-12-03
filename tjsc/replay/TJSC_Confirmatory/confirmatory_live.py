"""Fresh task groups, frozen static comparator and unchanged reserve implementation."""
from pathlib import Path
import sys, json, hashlib, random
W=Path(__file__).resolve().parent
sys.path.insert(0,str(W.parent/"ccf_b_20261201"))
import live
import opportunity as opp
import core
from tune_and_ablate import tune_select
POLICIES=("all_small","fixed","slack","h4","observed_only","tuned_static","reserve")
SEEDS=(2026120201,2026120202)
def main():
    path=W/"independent_cases.json"; manifest=core.load(W/"independent_manifest.json")
    cases={r["id"]:r for r in core.load(path)}
    assert len(cases)==48 and len({r["group"] for r in cases.values()})==24
    assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest["cases_sha256"]
    prior=core.load(W.parent/"stability_independent_20261201"/"independent_manifest.json")
    assert not (set(manifest["accepted"])&set(prior["accepted"]))
    assert not ({x["sha256"] for x in manifest["accepted"].values()}&{x["sha256"] for x in prior["accepted"].values()})
    inv={x["member"]:x for x in core.load(W/"independent_inventory.json")["members"]}
    assert all(not inv[r["source"]]["overlap"] for r in cases.values())
    tuned=core.load(W/"tuned_static.json")["conditions"]
    _,_,samples=core.pilot()
    p=core.profiles(samples)
    live.W=W
    live.cases=cases
    allrows=[]
    conditions=[(pattern,gap) for pattern in ("interleaved","burst") for gap in (1.37,2.11)]
    protocol={"cohort_sha256":manifest["cases_sha256"],"tuning_sha256":hashlib.sha256((W/"tuned_static.json").read_bytes()).hexdigest(),"conditions":conditions,"seeds":SEEDS,"policies":POLICIES,"deadlines":core.DEADLINES,"cap":128,"note":"No model outcomes from confirmatory cohort used in selection; controller unchanged."}
    planfile=W/"protocol.json"
    if planfile.exists():assert core.load(planfile)==json.loads(json.dumps(protocol))
    else:core.save(planfile,protocol)
    for pattern,gap in conditions:
        alpha=tuned[f"{pattern}/{gap}"]["alpha"]
        def select(policy,head,waiting,now,hist,profile,deadlines):
            if policy=="tuned_static":
                m=tune_select(head,waiting,now,hist,profile,deadlines,alpha)
                return m,{"alpha":alpha}
            return opp.select(policy,head,waiting,now,hist,profile,deadlines)
        live.select=select
        tag=f"{pattern}_{str(gap).replace('.','p')}"
        live.live_run(tag,p,[(gap,1.,pattern,seed) for seed in SEEDS],POLICIES)
        allrows.extend(core.load(W/tag/"summary.json"))
        core.save(W/"summary.json",allrows)
    assert len(allrows)==56 and sum(r["n"] for r in allrows)==2688
    (W/"live.done").write_text("56 audited matched runs, 2688 requests\n")
if __name__=="__main__":main()
