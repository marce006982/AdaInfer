from opportunity import *
from itertools import product
import random,json
from collections import defaultdict
test()
cases,outcomes,_=core.pilot()
groups=sorted({c["source"].split("/")[0] for c in cases.values()})
random.Random(2026120108).shuffle(groups)
gaps=(.75,1.06,1.37,1.75,2.11,2.75,3.5)
scales=(.5,.75,1.,1.25,1.5,2.)
totals=defaultdict(Counter); folds=defaultdict(Counter)
for f in range(4):
    held=set(groups[f*6:f*6+6])
    train={k:v for k,v in cases.items() if v["source"].split("/")[0] not in held}
    tests={k:v for k,v in cases.items() if k not in train}
    assert len(train)==36 and len(tests)==12
    p=core.profiles({(m,k):[outcomes[i,k] for i,c in train.items() if c["mode"]==m] for m in core.MODES for k in core.MODELS})
    for pattern,gap,scale,seed in product(core.PATTERNS,gaps,scales,range(2026120130,2026120142)):
        deadlines={m:d*scale for m,d in core.DEADLINES.items()}
        trace=core.make_trace(tests,pattern,seed,gap)
        for r in trace:r["deadline_s"]=deadlines[r["mode"]]
        for policy in POLICIES:
            v=replay(trace,policy,p,outcomes,deadlines)
            totals[pattern,gap,scale,policy].update(v)
            folds[pattern,gap,scale,policy,f].update(v)
    print("FOLD",f+1,flush=True)
rows=[]
for pattern,gap,scale in product(core.PATTERNS,gaps,scales):
    metrics={p:dict(totals[pattern,gap,scale,p]) for p in POLICIES}
    assert all(v["n"]==576 for v in metrics.values())
    rows.append(dict(pattern=pattern,gap=gap,deadline_scale=scale,metrics=metrics,folds={p:[dict(folds[pattern,gap,scale,p,f]) for f in range(4)] for p in POLICIES}))
core.save(W/"scan_summary.json",dict(protocol="group-disjoint cross validation, measured outcomes, not live GPU",groups=groups,rows=rows))
for pattern in core.PATTERNS:
    a=[r for r in rows if r["pattern"]==pattern]
    for p in ("opportunity","observed_only"):
        ds=[r["metrics"][p]["joint"]-max(v["joint"] for k,v in r["metrics"].items() if k not in ("opportunity","observed_only")) for r in a]
        print(pattern,p,"win/tie/loss",sum(d>0 for d in ds),sum(d==0 for d in ds),sum(d<0 for d in ds),"mean",sum(ds)/len(ds),"max",max(ds),flush=True)
(W/"scan.done").write_text("84 cells x 8 policies x 576 positions complete\n")
