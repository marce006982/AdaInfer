from pathlib import Path
import sys, json, math, statistics, random
from collections import defaultdict, Counter
from itertools import product
W=Path(__file__).resolve().parent
sys.path.insert(0,str(W.parent/"ccf_b_20261201"))
from opportunity import *
W=Path(__file__).resolve().parent
OUT=W
ALPHAS=(0.5,0.75,1.,1.1,1.25,1.5,2.,3.,4.,100.)
CONDITIONS=list(product(("interleaved","burst"),(1.37,2.11)))
def tune_select(head,waiting,now,hist,p,deadlines,alpha):
    return L if head["mode"]=="recovery" and head["due"]>now and head["due"]-now>=alpha*p["recovery",L].p90 else S

def variant_select(policy,head,waiting,now,hist,p,deadlines,q=.9):
    slack=head["due"]-now
    if head["mode"]!="recovery" or slack<=0:return S
    pl=p["recovery",L];ps=p["normal",S]
    ql=sorted(d for d,_ in pl.samples)[math.ceil(q*len(pl.samples))-1]
    qs=sorted(d for d,_ in ps.samples)[math.ceil(q*len(ps.samples))-1]
    if slack<ql:return S
    if len(hist)<2:return S
    normal=next((r for r in waiting if r["mode"]=="normal"),None)
    gaps=[b-a for a,b in zip(hist,hist[1:]) if b>a]
    age=now-hist[-1]
    residuals=[g-age for g in gaps if g>=age]
    residual=statistics.median(residuals) if residuals else 0.
    if policy=="queue_only" and normal is None:return L
    b=normal["due"]-now if normal is not None and policy!="history_only" else residual+deadlines["normal"]
    return L if ql+qs<=b else S

def run(trace,profile,outcomes,deadlines,chooser):
    clock=0.;n=0;hist=[];result=Counter()
    for i,r in enumerate(trace):
        clock=max(clock,r["offset_s"])
        while n<len(trace) and trace[n]["offset_s"]<=clock:
            hist.append(trace[n]["offset_s"]);n+=1
        def adapt(x):return dict(x,due=x["offset_s"]+x["deadline_s"])
        m=chooser(adapt(r),[adapt(x) for x in trace[i+1:n]],clock,hist,profile,deadlines)
        d,y=outcomes[r["id"],m];clock+=d
        result.update(n=1,joint=int(y and clock<=r["offset_s"]+r["deadline_s"]),large=int(m==L))
    return result

def main():
    cases,outcomes,samples=core.pilot()
    groups=sorted({c["source"].split("/")[0] for c in cases.values()})
    random.Random(2026120108).shuffle(groups)
    original=core.load(W.parent/"ccf_b_20261201"/"scan_summary.json")
    assert original["groups"]==groups
    variants={"queue_only":("queue_only",.9),"history_only":("history_only",.9),**{f"reserve_p{round(q*100)}":("reserve",q) for q in (.7,.8,.9,.95,1.)}}
    tuned=defaultdict(Counter); totals=defaultdict(Counter)
    for f in range(4):
        hold=set(groups[f*6:f*6+6]);train={k:v for k,v in cases.items() if v["source"].split("/")[0] not in hold};test={k:v for k,v in cases.items() if k not in train}
        p=core.profiles({(m,k):[outcomes[i,k] for i,c in train.items() if c["mode"]==m] for m in core.MODES for k in core.MODELS})
        for pattern,gap,scale in product(core.PATTERNS,(.75,1.06,1.37,1.75,2.11,2.75,3.5),(.5,.75,1.,1.25,1.5,2.)):
            deadlines={m:d*scale for m,d in core.DEADLINES.items()}
            for seed in range(2026120130,2026120142):
                trace=core.make_trace(test,pattern,seed,gap)
                for r in trace:r["deadline_s"]=deadlines[r["mode"]]
                for name,(v,q) in variants.items():
                    totals[pattern,gap,scale,name].update(run(trace,p,outcomes,deadlines,lambda *args:variant_select(v,*args,q=q)))
                if (pattern,gap) in CONDITIONS and scale==1.:
                    for alpha in ALPHAS:
                        tuned[pattern,gap,alpha].update(run(trace,p,outcomes,deadlines,lambda *args:tune_select(*args,alpha=alpha)))
        print("FOLD",f+1,flush=True)
    rows=[]
    for r in original["rows"]:
        k=(r["pattern"],r["gap"],r["deadline_scale"]);a={v:dict(totals[k+(v,)]) for v in variants}
        assert all(x["n"]==576 for x in a.values())
        assert a["reserve_p90"]["joint"]==r["metrics"]["reserve"]["joint"] and a["reserve_p90"]["large"]==r["metrics"]["reserve"]["large"],k
        rows.append(dict(r,variants=a))
    stats={}
    for v in variants:
        ds=[r["variants"][v]["joint"]-r["metrics"]["reserve"]["joint"] for r in rows]
        stats[v]={"wins":sum(x>0 for x in ds),"ties":sum(x==0 for x in ds),"losses":sum(x<0 for x in ds),"mean_pp":100*statistics.mean(ds)/576,"min":min(ds),"max":max(ds)}
    chosen={}
    for pattern,gap in CONDITIONS:
        a={str(alpha):dict(tuned[pattern,gap,alpha]) for alpha in ALPHAS}
        # Highest calibration count; tie favors fewer large calls, then larger alpha.
        best=max(ALPHAS,key=lambda x:(a[str(x)]["joint"],-a[str(x)]["large"],x))
        chosen[f"{pattern}/{gap}"]={"alpha":best,"grid":a}
    core.save(OUT/"tuned_static.json",{"selection":"Four group-disjoint development folds, same 12 development seeds; best joint count then fewer large calls; no fresh test outcomes","conditions":chosen})
    core.save(OUT/"ablation_grid.json",{"statistics":stats,"rows":rows})
    print("TUNED",json.dumps({k:{"alpha":v["alpha"],"joint":v["grid"][str(v["alpha"])]["joint"]} for k,v in chosen.items()}),flush=True)
    print("ABLATION",json.dumps(stats),flush=True)
    (OUT/"tune.done").write_text("Frozen development-only comparator and complete 84-cell ablations\n")
if __name__=="__main__":main()
