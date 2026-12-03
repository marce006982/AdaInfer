"""Causal expected marginal deadline externality, with a bounded renewal forecast."""
from pathlib import Path
import sys, statistics, math
from bisect import bisect_right
from collections import Counter
W=Path(__file__).resolve().parent
sys.path.insert(0,str(W.parent))
import core
S,L=core.MODELS
POLICIES=("all_small","fixed","slack","reserve","probability","h4","opportunity","observed_only")
def select(policy,head,waiting,now,history,profile,deadlines):
    mode=head["mode"]; slack=head["due"]-now
    if policy=="all_small" or mode=="normal" or slack<=0: return S,{}
    if policy=="fixed": return L,{}
    local=L if slack>=profile["recovery",L].p90 else S
    if policy=="slack": return local,{}
    gaps=[b-a for a,b in zip(history,history[1:]) if b>a]
    residuals=[g-(now-history[-1]) for g in gaps if g>=now-history[-1]] if gaps else []
    residual=statistics.median(residuals) if residuals else 0.
    if policy=="reserve":
        if len(history)<2:return S,{}
        normal=next((x for x in waiting if x["mode"]=="normal"),None)
        b=normal["due"]-now if normal else residual+deadlines["normal"]
        return (L if local==L and profile["recovery",L].p90+profile["normal",S].p90<=b else S),{}
    if policy=="probability":
        return max((S,L),key=lambda m:(profile[mode,m].prob(slack),-profile[mode,m].mean)),{}
    if policy=="h4":return core.select("adaptive",[head,*waiting],now,profile)
    assert policy in ("opportunity","observed_only")
    # Freeze identical downstream continuation under both head actions. Known queue
    # is served by the common small-model continuation at projected time.
    # Unknown arrivals have a class mixture (balanced prior; no trace lookahead).
    # Predict up to four upcoming renewal arrivals from observed gaps only.
    future=[]
    if policy=="opportunity" and gaps:
        gap=statistics.median(gaps)
        horizon=max(profile[mode,L].p90,profile[mode,S].p90)
        for k in range(4):
            offset=residual+k*gap
            if offset>horizon:break
            future.append(now+offset)
    def downstream(start):
        clock=start; score=0.
        for r in waiting:
            m=r["mode"]; p=profile[m,S]
            # common small-model continuation isolates delay cost from routing changes.
            score+=p.prob(r["due"]-clock); clock+=p.mean
        for a in future:
            clock=max(clock,a)
            score+=sum(profile[m,S].prob(a+deadlines[m]-clock) for m in core.MODES)/2
            clock+=sum(profile[m,S].mean for m in core.MODES)/2
        return score
    scores={}
    for m in (S,L):
        p=profile[mode,m]
        gain=p.prob(slack)
        tail=sum(downstream(now+d) for d,_ in p.samples)/len(p.samples)
        scores[m]=(gain,tail,gain+tail)
    selected=L if scores[L][2]>scores[S][2]+1e-12 else S
    return selected,{"head_gain":scores[L][0]-scores[S][0],"externality":scores[S][1]-scores[L][1],"net_gain":scores[L][2]-scores[S][2],"forecast_n":len(future),"arrived_n":len(waiting)}
def replay(trace,policy,profile,outcomes,deadlines):
    clock=0.; arrived=0; history=[]; counts=Counter()
    for i,r in enumerate(trace):
        clock=max(clock,r["offset_s"])
        while arrived<len(trace) and trace[arrived]["offset_s"]<=clock:
            history.append(trace[arrived]["offset_s"]);arrived+=1
        def adapt(x):return dict(x,due=x["offset_s"]+x["deadline_s"])
        m,detail=select(policy,adapt(r),[adapt(x) for x in trace[i+1:arrived]],clock,history,profile,deadlines)
        d,y=outcomes[r["id"],m]; clock+=d
        timely=clock<=r["offset_s"]+r["deadline_s"]
        counts.update(n=1,joint=int(y and timely),correct=int(y),timely=int(timely),large=int(m==L))
    return counts
def test():
    p=core.profiles({(m,k):[(.1,True)] if k==S else [(2.,True)] for m in core.MODES for k in core.MODELS})
    h={"mode":"recovery","due":4.}
    assert select("opportunity",h,[],0.,[0.],p,core.DEADLINES)[0]==S
    p=core.profiles({("normal",S):[(.1,True)],("normal",L):[(2.,True)],("recovery",S):[(.1,False)],("recovery",L):[(2.,True)]})
    assert select("opportunity",h,[],0.,[0.],p,core.DEADLINES)[0]==L
    assert select("opportunity",h,[{"mode":"normal","due":.5}],0.,[0.],p,core.DEADLINES)[0]==S
    assert select("opportunity",{"mode":"recovery","due":.05},[],0.,[0.],p,core.DEADLINES)[0]==S
    print("UNIT_OK",flush=True)
if __name__=="__main__":test()
