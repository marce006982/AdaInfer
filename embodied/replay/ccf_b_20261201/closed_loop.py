"""Native ALFWorld closed-loop recovery episodes, with multiple agents sharing one serial worker."""
from opportunity import *
from online import infer
import textworld,fast_downward
from alfworld.agents.environment.alfred_tw_env import AlfredDemangler
from functools import lru_cache
import time,json,random,re
fast_downward.pddl2sas=lru_cache(maxsize=12)(fast_downward.pddl2sas)
source=W.parent/"stability_independent_20261201"
cases=core.load(source/"independent_cases.json")
groups=sorted([c for c in cases if c["mode"]=="recovery"],key=lambda c:c["id"])
random.Random(2026120161).shuffle(groups)
# Fixed pre-inference subset, not chosen by model correctness.
groups=groups[:8]
_,_,samples=core.pilot()
profile=core.profiles(samples)
OUT=W/"closed_loop";OUT.mkdir(exist_ok=True)
def obs(s):return str(s.get("feedback","")).strip()
def create(c,start):
    path=source/"official"/c["source_sha256"][:12]/"game.tw-pddl"
    env=textworld.start(str(path),request_infos=textworld.EnvInfos(admissible_commands=True,won=True,objective=True),wrappers=[AlfredDemangler])
    s=env.reset()
    goal=str(s.get("objective") or "")
    if not goal or goal=="None":goal=obs(s).split("Your task is to:",1)[-1]
    history=[]
    if start=="recovery":
        for a in c["prefix"]:
            s,_,_=env.step(a);history.append((a,obs(s)))
    return dict(id=c["id"],env=env,state=s,goal=goal,history=history,mode="recovery" if start=="recovery" else "normal",steps=0,won=bool(s.get("won")),next=0.,seen={})
def parse(raw,n):
    m=re.findall(r"(?im)^\s*FINAL:\s*(\d+)\s*\.?\s*$",raw)
    if not m:m=re.findall(r"^\s*(\d+)\s*\.?\s*$",raw)
    return int(m[-1])-1 if m and 1<=int(m[-1])<=n else None
def prompt(agent):
    state=agent["state"]
    choices=sorted(set(state.get("admissible_commands") or ())-{"look","help","inventory"})
    if not choices:choices=sorted(set(state.get("admissible_commands") or ()))
    if not choices:raise RuntimeError("No admissible commands")
    history="\n".join(f"> {a}\n{r[:300]}" for a,r in agent["history"][-8:])
    options="\n".join(f"{i}. {a}" for i,a in enumerate(choices,1))
    return choices,f"Goal: {agent['goal']}\nRecent actions and observations:\n{history}\nCurrent observation:\n{obs(state)[:1000]}\nChoose the best admissible action to achieve the goal.\n{options}\nEnd with FINAL: number, with no text after the number."
def run(policy,start,block,cs):
    agents=[]
    try:
        for c in cs:agents.append(create(c,start))
        for m in core.MODELS:infer(m,16,"Choose 1. End with FINAL: 1.")
        epoch=time.monotonic()
        for i,a in enumerate(agents):a["next"]=i*.35
        hist=[]; events=[]; done=set()
        for a in agents:a["enqueued"]=False
        while len(done)<len(agents):
            eligible=[a for a in agents if a["id"] not in done]
            if not eligible:break
            if time.monotonic()-epoch>180:break
            now=time.monotonic()-epoch
            ready=sorted((a for a in eligible if a["next"]<=now),key=lambda a:(a["next"],a["id"]))
            if not ready:
                time.sleep(max(0,min(a["next"] for a in eligible)-now));continue
            for a in ready:
                if not a["enqueued"]:hist.append(a["next"]);a["enqueued"]=True
            hist.sort()
            def req(a):return dict(mode=a["mode"],due=a["next"]+core.DEADLINES[a["mode"]])
            a=ready[0];choices,question=prompt(a)
            model,detail=select(policy,req(a),[req(b) for b in ready[1:]],now,hist,profile,core.DEADLINES)
            answer=infer(model,128,question);finished=time.monotonic()-epoch
            timely=finished<=req(a)["due"]; idx=parse(answer["output"],len(choices))
            command=None; feedback="TIMEOUT" if not timely else "INVALID OUTPUT"
            old=obs(a["state"])
            if timely and idx is not None:
                command=choices[idx];a["state"],_,_=a["env"].step(command);feedback=obs(a["state"])
            a["steps"]+=1;a["history"].append((command or "(no action)",feedback))
            key=(old,command,feedback)
            a["seen"][key]=a["seen"].get(key,0)+1
            # Observable failure: timeout, malformed answer, simulator failure or repeated transition.
            failed=(not timely or idx is None or feedback=="Nothing happens." or a["seen"][key]>1)
            a["won"]=bool(a["state"].get("won",False))
            row=dict(id=a["id"],step=a["steps"],mode=a["mode"],arrived=a["next"],dispatch=now,completed=finished,deadline=req(a)["due"],model=model,detail=detail,timely=timely,command=command,feedback=feedback,won=a["won"],raw=answer["output"],choice_count=len(choices))
            events.append(row)
            with (OUT/f"{start}_{block}_{policy}.incomplete").open("a") as f:f.write(json.dumps(row)+"\n")
            a["mode"]="recovery" if failed else "normal"
            a["next"]=time.monotonic()-epoch+.35;a["enqueued"]=False
            if a["won"] or a["steps"]>=24:done.add(a["id"])
        results=[dict(id=a["id"],won=a["won"],steps=a["steps"]) for a in agents]
        path=OUT/f"{start}_{block}_{policy}.incomplete"
        path.replace(path.with_suffix(".jsonl"))
        return dict(start=start,block=block,policy=policy,episodes=results,requests=len(events),timely=sum(e["timely"] for e in events),large=sum(e["model"]==L for e in events),elapsed_s=time.monotonic()-epoch)
    finally:
        for a in agents:a["env"].close()
def main():
    plan=[(start,block,p) for start in ("recovery","reset") for block in range(2) for p in ("all_small","fixed","slack","opportunity")]
    core.save(OUT/"plan.json",dict(ids=[c["id"] for c in groups],plan=plan,max_steps=24,wall_limit=180,think_time=.35,late_action="discard"))
    rec=[]
    for start,block,p in plan:
        print("CLOSED",start,block,p,flush=True)
        incomplete=OUT/f"{start}_{block}_{p}.incomplete"
        if incomplete.exists():raise RuntimeError("Incomplete prior run; archive before retry")
        rec.append(run(p,start,block,groups[block*4:block*4+4]))
        core.save(OUT/"summary.json",rec)
    (OUT/"complete.done").write_text("16 matched closed-loop blocks, 64 episodes\n")
if __name__=="__main__":main()
