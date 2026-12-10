"""Versioned recovery-aware closed-loop evaluation; no changes to frozen v1."""
from closed_loop import create, obs, prompt, groups as dev_groups, cases, infer
from opportunity import *
import time, json, random, re, hashlib
from collections import defaultdict
OUT=W/"recovery_v2_20261201"
POLICIES=("all_small","all_large","fixed","slack","reserve","opportunity","progress_only","progress_queue")
MAX_STEPS=24
SEED=20261201119

def parse(raw, choices):
    # Explicit FINAL line takes priority. A numbered action is accepted only
    # when its suffix exactly equals the numbered admissible command.
    raw=raw.strip()
    lines=[x.strip() for x in raw.splitlines() if x.strip()]
    finals=[x for x in lines if re.match(r"(?i)^FINAL\s*:",x)]
    if finals:
        if len(finals)!=1:return None
        line=re.sub(r"(?i)^FINAL\s*:\s*","",finals[0])
    elif len(lines)==1:line=lines[0]
    else:return None
    m=re.fullmatch(r"(\d+)\s*\.?\s*",line)
    if m:
        i=int(m[1])-1
        return i if 0<=i<len(choices) else None
    m=re.fullmatch(r"(\d+)\s*[.)]\s*(.+)",line)
    if m:
        i=int(m[1])-1
        return i if 0<=i<len(choices) and m[2].strip()==choices[i] else None
    return choices.index(line) if line in choices else None

def fp(a):
    s=a["state"]
    return hashlib.sha256(json.dumps([obs(s),sorted(s.get("admissible_commands") or ())],ensure_ascii=False).encode()).hexdigest()

def update_debt(debt, failed, novel):
    # Persistent debt survives a single successful transition.
    return min(8,debt+2) if failed else max(0,debt-1) if novel else min(8,debt+1)

def choose(policy,head,waiting,now,hist,profile):
    if policy=="all_large":return (L if head["due"]>now else S),{}
    if policy not in ("progress_only","progress_queue"):
        return select(policy,head,waiting,now,hist,profile,core.DEADLINES)
    slack=head["due"]-now
    if slack<=0:return S,{"expired":True}
    debt=head["debt"]
    mode="recovery" if debt>0 or head["mode"]=="recovery" else "normal"
    # The original deadline is unchanged; debt changes estimated marginal value, not the SLA.
    weight=1.+debt
    head_probs={m:profile[mode,m].prob(slack) for m in (S,L)}
    def tail(clock):
        score=0.
        for r in waiting:
            p=profile[r["mode"],S]
            score+=(1.+r["debt"])*p.prob(r["due"]-clock)
            clock+=p.mean
        return score
    scores={}
    for m in (S,L):
        p=profile[mode,m]
        downstream=sum(tail(now+d) for d,_ in p.samples)/len(p.samples) if policy=="progress_queue" else 0.
        scores[m]=weight*head_probs[m]+downstream
    selected=L if scores[L]>scores[S]+1e-12 else S
    return selected,{"debt":debt,"weight":weight,"profile_mode":mode,"head_gain":head_probs[L]-head_probs[S],"net_gain":scores[L]-scores[S],"externality":weight*(head_probs[L]-head_probs[S])-(scores[L]-scores[S])}

def test():
    options=["go to shelf 4","take sponge"]
    for raw,i in [("1",0),("FINAL: 2.",1),("2. take sponge",1),("FINAL: 2. take sponge",1),("thought\nFINAL: 1",0),("take sponge",1)]:
        assert parse(raw,options)==i,(raw,i)
    for raw in ["2. go to shelf 4","3","0","1. take sponge","1. go to shelf 4\n2. take sponge","FINAL: 1\nFINAL: 2","1. unrelated"]:
        assert parse(raw,options) is None,raw
    assert update_debt(0,True,False)==2 and update_debt(4,False,True)==3 and update_debt(8,True,False)==8
    p=core.profiles({("normal",S):[(.1,True)],("normal",L):[(2.,True)],("recovery",S):[(.1,False),(.1,True)],("recovery",L):[(2.,True)]})
    h={"mode":"recovery","due":4.,"debt":0}
    q=[{"mode":"normal","due":.5,"debt":0}]
    assert choose("progress_queue",h,q,0.,[0.],p)[0]==S
    assert choose("progress_queue",dict(h,debt=3),q,0.,[0.],p)[0]==L
    assert choose("progress_queue",dict(h,debt=8,due=.5),q,0.,[0.],p)[0]==S
    print("V2_UNIT_OK",flush=True)

def calibration():
    # Same development cases and measurements. Re-score using the exact menu.
    cs,_,_=core.pilot()
    rows=defaultdict(list); changed=defaultdict(Counter)
    for l in (core.PILOT/"requests.jsonl").read_text().splitlines():
        x=json.loads(l)
        if x["cap"]!=128:continue
        c=cs[x["id"]]; idx=parse(x["output"],c["choices"])
        before=core.action(x["output"],c["choices"]) in c["accepted"]
        after=idx is not None and idx+1 in c["accepted"]
        k=(c["mode"],x["model"])
        rows[k].append((x["latency_s"],after))
        changed[k].update(n=1,old=int(before),new=int(after),valid=int(idx is not None))
    assert all(len(v)==24 for v in rows.values()) and len(rows)==4
    core.save(OUT/"corrected_calibration.json",{f"{a}/{b}":dict(changed[a,b]) for a,b in rows})
    return core.profiles(rows)

def audit_v1():
    counts=defaultdict(Counter)
    for p in (W/"closed_loop").glob("*.jsonl"):
        for line in p.open():
            x=json.loads(line); k=(p.stem.rsplit("_",1)[-1],x["model"])
            invalid=x["feedback"]=="INVALID OUTPUT"
            # Original logs lack action menus: count format candidates, not correctness.
            counts[k].update(n=1,invalid=int(invalid),numbered_action_rejected=int(invalid and bool(re.fullmatch(r"\s*\d+\s*[.)]\s*[^\r\n]+\s*",x["raw"]))))
    core.save(OUT/"v1_format_audit.json",{f"{a}/{b}":dict(v) for (a,b),v in counts.items()})
    print("V1_FORMAT_AUDIT",dict(counts),flush=True)

def run(policy,start,block,cs,profile,phase):
    agents=[]
    path=OUT/f"{phase}_{start}_{block}_{policy}.jsonl"
    result_path=path.with_suffix(".result.json")
    if path.exists() and result_path.exists():
        rows=[json.loads(l) for l in path.open()]
        result=core.load(result_path)
        assert len(rows)==result["requests"] and all(x["policy"]==policy for x in rows)
        return result
    temp=path.with_suffix(".incomplete")
    if temp.exists():
        dest=temp.with_name(temp.name+"."+str(time.time_ns())+".archived")
        temp.rename(dest)
    try:
        for c in cs:
            a=create(c,start)
            a["debt"]=2 if start=="recovery" else 0
            a["visited"]={fp(a)}
            agents.append(a)
        for m in core.MODELS:infer(m,16,"Choose 1. End with FINAL: 1.")
        epoch=time.monotonic()
        for i,a in enumerate(agents):a["next"]=i*.35;a["enqueued"]=False
        hist=[];events=[];done=set()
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
            def req(a):return dict(mode=a["mode"],due=a["next"]+core.DEADLINES[a["mode"]],debt=a["debt"])
            a=ready[0];choices,question=prompt(a)
            h=req(a);q=[req(b) for b in ready[1:]]
            model,detail=choose(policy,h,q,now,hist,profile)
            answer=infer(model,128,question);finished=time.monotonic()-epoch
            timely=finished<=h["due"];idx=parse(answer["output"],choices)
            old=fp(a);command=None;feedback="TIMEOUT" if not timely else "INVALID OUTPUT"
            if timely and idx is not None:
                command=choices[idx];a["state"],_,_=a["env"].step(command);feedback=obs(a["state"])
            new=fp(a)
            novel=new not in a["visited"]
            a["visited"].add(new)
            a["steps"]+=1;a["history"].append((command or "(no action)",feedback))
            key=(old,command,new)
            a["seen"][key]=a["seen"].get(key,0)+1
            failed=(not timely or idx is None or feedback=="Nothing happens." or a["seen"][key]>1)
            a["won"]=bool(a["state"].get("won",False))
            debt_next=update_debt(a["debt"],failed,novel)
            row=dict(policy=policy,id=a["id"],step=a["steps"],mode=a["mode"],arrived=a["next"],dispatch=now,completed=finished,deadline=h["due"],model=model,detail=detail,timely=timely,command=command,feedback=feedback,won=a["won"],raw=answer["output"],choices=choices,parsed=idx,novel=novel,failed=failed,debt=a["debt"],debt_next=debt_next,queue=q,history=hist.copy())
            assert idx==parse(row["raw"],row["choices"]) and (command is None or choices[idx]==command)
            assert choose(policy,h,q,now,hist,profile)[0]==model
            events.append(row)
            with temp.open("a") as f:f.write(json.dumps(row)+"\n")
            a["mode"]="recovery" if failed else "normal";a["debt"]=debt_next
            a["next"]=time.monotonic()-epoch+.35;a["enqueued"]=False
            if a["won"] or a["steps"]>=MAX_STEPS:done.add(a["id"])
        result=dict(phase=phase,start=start,block=block,policy=policy,episodes=[dict(id=a["id"],won=a["won"],steps=a["steps"]) for a in agents],requests=len(events),timely=sum(x["timely"] for x in events),invalid=sum(x["parsed"] is None for x in events),large=sum(x["model"]==L for x in events),elapsed_s=time.monotonic()-epoch)
        temp.replace(path);core.save(result_path,result)
        return result
    finally:
        for a in agents:a["env"].close()

def main():
    test();audit_v1();p=calibration()
    dev_ids={c["id"] for c in dev_groups}
    hold=sorted([c for c in cases if c["mode"]=="recovery" and c["id"] not in dev_ids],key=lambda c:c["id"])
    random.Random(SEED).shuffle(hold)
    assert len(dev_groups)==8 and len(hold)==16 and not (dev_ids&{c["id"] for c in hold})
    phases=[("development",dev_groups),("validation",hold)]
    plan=[]
    for phase,group in phases:
        for start in ("recovery","reset"):
            for block in range(len(group)//4):
                order=list(POLICIES);random.Random(SEED+block+len(group)+(start=="reset")*100).shuffle(order)
                for policy in order:plan.append((phase,start,block,policy,[c["id"] for c in group[block*4:block*4+4]]))
    protocol=dict(plan=plan,policies=POLICIES,dev_ids=sorted(dev_ids),validation_ids=[c["id"] for c in hold],max_steps=MAX_STEPS,wall_limit=180,think_time=.35,deadlines=core.DEADLINES,parser="strict menu-consistent numbered action",controller="persistent failure debt; debt-weighted timely-success marginal gain and observed queue externality; no future labels")
    core.save(OUT/"plan.json",protocol)
    lookup={c["id"]:c for c in cases}
    rec=[]
    for i,(phase,start,block,policy,ids) in enumerate(plan,1):
        print("V2_RUN",i,len(plan),phase,start,block,policy,flush=True)
        r=run(policy,start,block,[lookup[k] for k in ids],p,phase)
        rec.append(r);core.save(OUT/"summary.json",rec)
        print("V2_RESULT",policy,"wins",sum(x["won"] for x in r["episodes"]),"invalid",r["invalid"],"large",r["large"],flush=True)
    (OUT/"complete.done").write_text(f"{len(rec)} audited blocks\n")

if __name__=="__main__":
    if "--audit-only" in sys.argv:
        test();audit_v1();calibration()
    else:main()
