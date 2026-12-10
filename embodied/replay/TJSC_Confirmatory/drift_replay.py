"""Predefined two-regime arrival changes, development-only measured-outcome replay."""
from pathlib import Path
import sys,statistics,random,json
from itertools import product
from collections import defaultdict,Counter
W=Path(__file__).resolve().parent
sys.path.insert(0,str(W.parent/"ccf_b_20261201"))
import opportunity as opp
import core
from tune_and_ablate import run,tune_select
GAPS=(1.37,2.11)
DIRECTIONS=("slow_to_fast","fast_to_slow")
POLICIES=opp.POLICIES+("tuned_static",)
def shifted(trace,gap,direction):
    intervals=[b["offset_s"]-a["offset_s"] for a,b in zip(trace,trace[1:])]
    n=len(intervals)//2
    factors=(1.5,.5) if direction=="slow_to_fast" else (.5,1.5)
    v=[x*factors[int(i>=n)] for i,x in enumerate(intervals)]
    scale=gap/statistics.mean(v)
    pos=0.;result=[dict(trace[0],offset_s=0.)]
    for x,r in zip(v,trace[1:]):
        pos+=x*scale;result.append(dict(r,offset_s=pos))
    assert abs(result[-1]["offset_s"]/(len(trace)-1)-gap)<1e-9
    return result
def main():
    cases,outcomes,_=core.pilot()
    groups=core.load(W.parent/"ccf_b_20261201"/"scan_summary.json")["groups"]
    tuned=core.load(W/"tuned_static.json")["conditions"]
    counts=defaultdict(Counter)
    for f in range(4):
        held=set(groups[f*6:f*6+6]);train={k:v for k,v in cases.items() if v["source"].split("/")[0] not in held};test={k:v for k,v in cases.items() if k not in train}
        p=core.profiles({(m,k):[outcomes[i,k] for i,c in train.items() if c["mode"]==m] for m in core.MODES for k in core.MODELS})
        for pattern,gap,direction,seed in product(core.PATTERNS,GAPS,DIRECTIONS,range(2026120203,2026120215)):
            trace=shifted(core.make_trace(test,pattern,seed,gap),gap,direction)
            for policy in POLICIES:
                if policy=="tuned_static":
                    a=tuned[f"{pattern}/{gap}"]["alpha"]
                    r=run(trace,p,outcomes,core.DEADLINES,lambda *args:tune_select(*args,alpha=a))
                else:r=opp.replay(trace,policy,p,outcomes,core.DEADLINES)
                counts[pattern,gap,direction,policy].update(r)
    rows=[]
    for pattern,gap,direction in product(core.PATTERNS,GAPS,DIRECTIONS):
        m={p:dict(counts[pattern,gap,direction,p]) for p in POLICIES}
        assert all(v["n"]==576 for v in m.values())
        rows.append(dict(pattern=pattern,gap=gap,direction=direction,metrics=m))
        print(pattern,gap,direction,{p:v["joint"] for p,v in m.items()},flush=True)
    stats={}
    for p in POLICIES:
        ds=[r["metrics"]["reserve"]["joint"]-r["metrics"][p]["joint"] for r in rows]
        stats[p]={"win":sum(d>0 for d in ds),"tie":sum(d==0 for d in ds),"loss":sum(d<0 for d in ds),"mean_pp":100*statistics.mean(ds)/576}
    core.save(W/"drift_replay.json",{"protocol":"All 8 conditions; 4 group-disjoint development folds, 12 new seeds; first half interval factor 1.5 vs second half 0.5 or reverse, renormalized to same mean; measured replay only; static comparator frozen from stationary development tuning", "rows":rows,"stats":stats})
    print("DRIFT_STATS",json.dumps(stats),flush=True)
    (W/"drift_replay.done").write_text("8 cells x 9 policies x 576 positions\n")
if __name__=="__main__":main()
