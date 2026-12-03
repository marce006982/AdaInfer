"""Development-only cross-validated reservation variants using measured outcomes."""
from opportunity import *
from itertools import product
from collections import defaultdict
import random,json
OUT=W/"recovery_v2_20261201"
VARIANTS=("reserve_gain","projected_reserve","empirical_reserve","empirical_reserve_all")
def decision(policy,h,waiting,now,hist,p,deadlines):
    mode=h["mode"]; slack=h["due"]-now
    if mode=="normal" or slack<=0:return S
    if policy=="reserve_gain":
        m,_=select("reserve",h,waiting,now,hist,p,deadlines)
        return L if m==L and p[mode,L].prob(slack)>p[mode,S].prob(slack) else S
    gaps=[b-a for a,b in zip(hist,hist[1:]) if b>a]
    age=now-hist[-1] if hist else 0.
    residuals=[g-age for g in gaps if g>=age]
    if not residuals:residuals=[0.]
    # Compare both head actions with a common small-model continuation.
    # Only the nearest observed normal request is protected; absent it,
    # a renewal residual gives one hypothetical future normal arrival.
    pos=next((i for i,r in enumerate(waiting) if r["mode"]=="normal"),None)
    if policy=="projected_reserve":
        if len(hist)<2:return S
        if pos is not None:
            budget=waiting[pos]["due"]-now-sum(p[r["mode"],S].p90 for r in waiting[:pos])
        else:
            budget=statistics.median(residuals)+deadlines["normal"]-sum(p[r["mode"],S].p90 for r in waiting)
        return L if p[mode,L].p90<=slack and p[mode,L].p90+p["normal",S].p90<=budget and p[mode,L].prob(slack)>p[mode,S].prob(slack) else S
    def tail(t):
        v=0.
        for r in waiting:
            q=p[r["mode"],S]
            if policy=="empirical_reserve_all" or r["mode"]=="normal":
                v+=q.prob(r["due"]-t)
            t+=q.mean
            if r["mode"]=="normal" and policy=="empirical_reserve":return v
        if pos is None and gaps:
            q=p["normal",S]
            v+=sum(q.prob(a+deadlines["normal"]-max(a,t)) for a in [now+r for r in residuals])/len(residuals)
        return v
    # Evaluate expected joint utility; no hard improvement threshold.
    scores={m:p[mode,m].prob(slack)+sum(tail(now+d) for d,_ in p[mode,m].samples)/len(p[mode,m].samples) for m in (S,L)}
    return L if scores[L]>scores[S]+1e-12 else S
def replay_v(trace,policy,profile,outcomes,deadlines):
    clock=0.;arrived=0;hist=[];counts=Counter()
    for i,r in enumerate(trace):
        clock=max(clock,r["offset_s"])
        while arrived<len(trace) and trace[arrived]["offset_s"]<=clock:
            hist.append(trace[arrived]["offset_s"]);arrived+=1
        def adapt(x):return dict(x,due=x["offset_s"]+x["deadline_s"])
        m=decision(policy,adapt(r),[adapt(x) for x in trace[i+1:arrived]],clock,hist,profile,deadlines)
        d,y=outcomes[r["id"],m];clock+=d
        counts.update(n=1,joint=int(y and clock<=r["offset_s"]+r["deadline_s"]),large=int(m==L))
    return counts
def main():
    cases,outcomes,_=core.pilot()
    orig=core.load(W/"scan_summary.json")
    groups=orig["groups"]; totals=defaultdict(Counter)
    gaps=(.75,1.06,1.37,1.75,2.11,2.75,3.5); scales=(.5,.75,1.,1.25,1.5,2.)
    for f in range(4):
        held=set(groups[f*6:f*6+6]);train={k:v for k,v in cases.items() if v["source"].split("/")[0] not in held};tests={k:v for k,v in cases.items() if k not in train}
        assert len(train)==36 and len(tests)==12
        p=core.profiles({(m,k):[outcomes[i,k] for i,c in train.items() if c["mode"]==m] for m in core.MODES for k in core.MODELS})
        for pattern,gap,scale,seed in product(core.PATTERNS,gaps,scales,range(2026120130,2026120142)):
            deadlines={m:d*scale for m,d in core.DEADLINES.items()}
            trace=core.make_trace(tests,pattern,seed,gap)
            for r in trace:r["deadline_s"]=deadlines[r["mode"]]
            for pol in VARIANTS:totals[pattern,gap,scale,pol].update(replay_v(trace,pol,p,outcomes,deadlines))
        print("FOLD",f+1,flush=True)
    rows=[]
    for r in orig["rows"]:
        new={p:dict(totals[r["pattern"],r["gap"],r["deadline_scale"],p]) for p in VARIANTS}
        assert all(v["n"]==576 for v in new.values())
        rows.append(dict(r,metrics={**r["metrics"],**new}))
    stats={}
    for p in VARIANTS:
        stats[p]={}
        for baseline in ("reserve","all_small","opportunity","best_original"):
            ds=[r["metrics"][p]["joint"]-(max(v["joint"] for k,v in r["metrics"].items() if k not in VARIANTS) if baseline=="best_original" else r["metrics"][baseline]["joint"]) for r in rows]
            stats[p][baseline]={"win":sum(d>0 for d in ds),"tie":sum(d==0 for d in ds),"loss":sum(d<0 for d in ds),"mean_delta":sum(ds)/len(ds),"max_delta":max(ds)}
    core.save(OUT/"reservation_scan.json",dict(protocol="same four development group folds; measured outcome replay only",rows=rows,statistics=stats))
    print(json.dumps(stats,indent=2),flush=True)
    (OUT/"reservation_scan.done").write_text("84 cells x 4 new policies x 576 positions\n")
if __name__=="__main__":main()
