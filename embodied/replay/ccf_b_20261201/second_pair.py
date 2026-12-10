"""Alternative family/size pair: Qwen3-0.6B Q4_K_M vs Phi-4 14B Q4_K_M.
Internal model key 4B refers to Phi-4 only for this campaign.
"""
from live import *
import statistics
folder=W/"pair2_calibration";folder.mkdir(exist_ok=True)
core.save(folder/"models.json",{S:"Qwen3-0.6B-Q4_K_M.gguf",L:"phi-4-Q4_K_M.gguf (14B)"})
path=folder/"observations.jsonl"
rows=[json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
seen={(r["id"],r["model"]) for r in rows}
jobs=list(product(sorted(cal),core.MODELS));random.Random(2026120171).shuffle(jobs)
for m in core.MODELS:infer(m,16,"Choose 1. End with FINAL: 1.")
for cid,m in jobs:
    if (cid,m) in seen:continue
    c=cal[cid];a=infer(m,128,c["prompt"])
    row=dict(id=cid,mode=c["mode"],model=m,correct=core.action(a["output"],c["choices"]) in c["accepted"],**a)
    with path.open("a") as f:f.write(json.dumps(row)+"\n")
    rows.append(row);seen.add((cid,m))
    print("PAIR2_CAL",len(rows),96,flush=True)
assert len(rows)==len(seen)==96
p=core.profiles({(mode,m):[(r["latency_s"],r["correct"]) for r in rows if r["mode"]==mode and r["model"]==m] for mode,m in product(core.MODES,core.MODELS)})
q=p["recovery",L].p90
# Normalize both deadlines and arrival intervals relative to new measured large-model P90;
# preserve original absolute conditions too in a small fixed-deadline stress block.
ratio=max(1.,q/2.900)
core.save(folder/"profile.json",{"models":{S:"Qwen3-0.6B",L:"Phi-4 14B"},"scale":ratio,"profile":{f"{m}/{k}":dict(samples=v.samples,mean=v.mean,p90=v.p90,correct=len(v.correct_durations)) for (m,k),v in p.items()}})
(folder/"complete.done").write_text("96 paired calibration observations\n")
conditions=[(g*ratio,ratio,"burst",seed) for g in (1.37,2.11) for seed in (2026120172,2026120173)]
live_run("pair2_live",p,conditions,("all_small","fixed","slack","reserve","probability","opportunity"))
