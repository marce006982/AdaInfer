#!/usr/bin/env python3
"""Confirmatory Orin online runs at fixed nominal load 0.5; original policies and foreground protocol."""
import json, math, statistics, subprocess, sys, time, traceback
from pathlib import Path
from types import SimpleNamespace
import pilot as P
ai,mp=P.ai,P.mp
ROOT=P.ROOT
sys.path[:0]=[str(ROOT.parent),str(ROOT.parent/'ccf_b_20261201')]
import core, opportunity as original, measure_contention as mc
OUT=P.OUT/'confirmatory_load05'
OUT.mkdir(exist_ok=True)
LOAD=.5
POLICIES=('all_small','slack','AdaInfer')
D=P.data
def save_events(path,rows):
    tmp=path.with_suffix('.partial')
    tmp.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    tmp.replace(path)
def aggregate(records):
    out={}
    for policy in POLICIES:
        a=[r for r in records if r['policy']==policy]
        if not a:continue
        n=sum(r['n'] for r in a)
        rn=sum(r['by_kind']['routine']['n'] for r in a)
        out[policy]=dict(runs=len(a),n=n,J=sum(r['timely_correct']*r['n'] for r in a)/n,
             routine_miss=sum(r['by_kind']['routine']['deadline_miss']*r['by_kind']['routine']['n'] for r in a)/rn,
             large_calls=sum(r['large_calls'] for r in a),
             vision_jobs=sum(r.get('vision_jobs',0) for r in a),
             vision_miss=sum(r.get('vision_jobs',0)*r.get('vision_deadline_miss',0) for r in a)/max(1,sum(r.get('vision_jobs',0) for r in a)))
    return out
def main():
    assert json.loads((P.OUT/'screen.done').read_text())['selected']['family']=='qwen25'
    assert json.loads((P.OUT/'screen.done').read_text())['selected']['variant']=='grammar'
    rows={(r['role'],r['id'],r['model']):r for r in mp.prior(P.OUT/'selected/e3_1.jsonl')}
    assert len(rows)==576
    gate=json.loads((P.OUT/'selected/e3_1.done').read_text())['recovery_gate'];assert gate
    samples={(mode,m):[(rows['calibration',c['id'],m]['latency_ms']/1000,rows['calibration',c['id'],m]['correct']) for c in D['calibration'] if (c['kind']=='recovery')==(mode=='recovery')] for mode in ('normal','recovery') for m in ai.MODELS}
    profiles=core.profiles(samples);reference=statistics.mean(t for mode in ('normal','recovery') for t,_ in samples[mode,'0.6B'])
    assert abs(reference-json.loads((P.OUT/'selected/load_sweep.done').read_text())['reference_s'])<1e-12
    cases={c['id']:c for c in D['evaluation']}
    ai.query=lambda cap,m,c:P.query(cap,m,c,'grammar')
    baseline=OUT/'visual_alone.jsonl'
    if not baseline.exists():
        subprocess.run([str(ROOT/'foreground_blur'),'steady','.04','6',str(baseline)],check=True,timeout=30)
    unit=statistics.median(r['service_s'] for r in mp.prior(baseline))
    assert math.isfinite(unit) and unit>0
    commands={}
    for m,port in zip(ai.MODELS,(18343,18344)):
        cmd=list(P.metadata['commands'][m]);cmd[cmd.index('--port')+1]=str(port);cmd[cmd.index('-m')+1]=str(P.pairs['qwen25'][m]);commands[m]=cmd
    mp.marker(OUT/'protocol.json',nominal_llm_load=LOAD,reference_s=reference,mean_gap_s=reference/LOAD,seed=list(ai.SEEDS),workloads=ai.WORKLOADS,policies=POLICIES,conditions=mc.CONDITIONS,model_aliases={'0.6B':'Qwen2.5-1.5B','4B':'Qwen2.5-7B'},commands=commands,isolated_visual_job_s=unit,notes='Frozen selected prompt/grammar and fixed P90; complete 36 online runs and 45 contention runs, balanced 64-request prefix. No adaptive selection based on results.')
    mixed=[];fore=[]
    print('PROTOCOL_READY',reference,unit,flush=True)
    with P.servers('qwen25',list(ai.MODELS)) as cap:
        for i,seed in enumerate(ai.SEEDS):
            for j,w in enumerate(ai.WORKLOADS):
                trace=ai.case_mix(D['evaluation'],w,seed,reference/LOAD)
                turn=(i+j)%3
                for policy in POLICIES[turn:]+POLICIES[:turn]:
                    stem=f'mixed_{w}_{seed}_{policy}'
                    done=OUT/f'{stem}.json'
                    if done.exists():record=json.loads(done.read_text())
                    else:
                        raw=ai.run_series(cap,cases,trace,policy,profiles,gate,original)
                        assert len(raw)==128 and [r['id'] for r in raw]==[r['id'] for r in trace]
                        save_events(OUT/f'{stem}_llm.jsonl',raw)
                        record=dict(workload=w,seed=seed,policy=policy,nominal_load=LOAD,**ai.summarize(raw,core))
                        record['timely_by_kind']={k:sum(r['correct'] and r['timely'] for r in raw if r['kind']==k) for k in ai.DEADLINES}
                        mp.marker(done,**record)
                    mixed.append(record);mp.marker(OUT/'mixed.progress',rows=mixed,aggregate=aggregate(mixed))
                    print('MIXED',len(mixed),'/36',w,seed,policy,round(record['timely_correct']*100,2),flush=True)
        assert len(mixed)==36
        mp.marker(OUT/'mixed.done',rows=mixed,aggregate=aggregate(mixed))
        args=SimpleNamespace(binary=ROOT/'foreground_blur')
        for i,seed in enumerate(ai.SEEDS):
            trace=ai.case_mix(D['evaluation'],'W2',seed,reference/LOAD)[:64]
            assert len({r['kind'] for r in trace})==4
            for j,(condition,vload) in enumerate(mc.CONDITIONS.items()):
                turn=(i+j)%3
                for policy in POLICIES[turn:]+POLICIES[:turn]:
                    stem=f'foreground_{condition}_{seed}_{policy}'
                    done=OUT/f'{stem}.json'
                    if done.exists():record=json.loads(done.read_text())
                    else:
                        vpath=OUT/f'{stem}_visual.jsonl'
                        if vpath.exists():vpath.rename(vpath.with_name(vpath.stem+f'.interrupted_{int(time.time())}.jsonl'))
                        result,raw=mc.run_pair(args,cap,cases,trace,condition,policy,max(unit/vload,.0005) if vload else None,vpath,profiles,gate,original,core)
                        assert len(raw)==64 and [r['id'] for r in raw]==[r['id'] for r in trace]
                        save_events(OUT/f'{stem}_llm.jsonl',raw)
                        record=dict(condition=condition,seed=seed,policy=policy,nominal_load=LOAD,nominal_vision_load=vload,**result)
                        record['timely_by_kind']={k:sum(r['correct'] and r['timely'] for r in raw if r['kind']==k) for k in ai.DEADLINES}
                        mp.marker(done,**record)
                    fore.append(record);mp.marker(OUT/'foreground.progress',rows=fore,active_aggregate=aggregate([r for r in fore if r['condition']!='F0']))
                    print('FOREGROUND',len(fore),'/45',condition,seed,policy,round(record['timely_correct']*100,2),flush=True)
    assert len(fore)==45
    mp.marker(OUT/'campaign.done',mixed=mixed,foreground=fore,mixed_aggregate=aggregate(mixed),foreground_active_aggregate=aggregate([r for r in fore if r['condition']!='F0']))
    todo=ROOT/'TODO.md';s=todo.read_text();s=s.replace('- [ ] Qwen2.5 0.5 confirmatory online:','- [x] Qwen2.5 0.5 confirmatory online:');todo.write_text(s)
    print('CONFIRMATORY_DONE',flush=True)
if __name__=='__main__':
    try:main()
    except Exception as e:
        mp.marker(OUT/'campaign.failed',error=str(e),traceback=traceback.format_exc());raise
