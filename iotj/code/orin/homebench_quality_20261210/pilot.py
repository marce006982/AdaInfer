#!/usr/bin/env python3
"""Frozen HomeBench prompt/grammar and model-family screening; no evaluation tuning."""
import collections, contextlib, hashlib, json, math, random, statistics, subprocess, sys, time, traceback
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1]
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import measure_aiot as ai
import measure_phases as mp
from prepare_aiot import SYSTEM, score
DATA=ROOT/'aiot_cases.json'
assert hashlib.sha256(DATA.read_bytes()).hexdigest()==ai.DATASET_SHA256
data=json.loads(DATA.read_text())
assert not set(data['manifest']['calibration']['homes']) & set(data['manifest']['evaluation']['homes'])
metadata=json.loads((ROOT/'e3/metadata.json').read_text())
old={(r['role'],r['id'],r['model']):r for r in mp.prior(ROOT/'e3/e3_1.jsonl')}
weights=ROOT.parent/'tjsc_p0_20261204/weights'
pairs={'qwen3':None,'qwen25':{'0.6B':weights/'qwen2.5-1.5b-instruct-q4_k_m.gguf','4B':weights/'qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf'}}
PROMPTS={
'routine': 'Return exactly one function call in braces. Copy the complete room.device.operation name from Available controls. Replace parameter names with actual positional values. Never use quotes, parameter names, equals signs, JSON keys or explanations. Examples: set a den fan to high -> {den.fan.set_speed(high)}; set a den thermostat to 23 -> {den.thermostat.set_temperature(23)}; switch off a den lamp -> {den.lamp.turn_off()}.',
'composite':'Return all requested calls, comma-separated inside a single pair of braces. Copy complete names from Available controls. Use positional values with no quotes, parameter names, equals signs or JSON keys. Example: turn on a den lamp and set a porch fan to low -> {den.lamp.turn_on(),porch.fan.set_speed(low)}.',
'query':'Read the requested field from the supplied telemetry. For state use the device state; for an attribute use its value field. Return exactly the raw scalar in braces, without a key, quotes, unit or explanation. Examples: state off -> {off}; temperature value 24 -> {24}; mode cool -> {cool}.'}
GRAM={
'query':r'''root ::= "{" [a-zA-Z0-9_.+ -]+ "}"''',
'routine':r'''root ::= "{" ws (call | "error_input") ws "}"
call ::= ident "." ident "." ident "(" arg? ")"
ident ::= [a-zA-Z0-9_]+
arg ::= [a-zA-Z0-9_.%+-]+
ws ::= [ \t]*''',
'composite':r'''root ::= "{" ws item (ws "," ws item)* ws "}"
item ::= call | "error_input"
call ::= ident "." ident "." ident "(" arg? ")"
ident ::= [a-zA-Z0-9_]+
arg ::= [a-zA-Z0-9_.%+-]+
ws ::= [ \t]*'''}
original_call=mp.call
def query(cap,model,case,variant):
    kind=case['kind']
    sysmsg=SYSTEM if variant=='zero' or kind=='recovery' else SYSTEM+' '+PROMPTS[kind]
    prefix='' if cap.args.active_pair=='Qwen2.5' else '<think>\n\n</think>\n\n'
    message=f'<|im_start|>system\n{sysmsg}<|im_end|>\n<|im_start|>user\n{case["prompt"]}<|im_end|>\n<|im_start|>assistant\n{prefix}'
    tokens=cap.tokens(model,message,special=True)
    assert len(tokens)+case['cap']<=4608
    grammar=GRAM.get(kind) if variant=='grammar' else None
    if grammar:
        def patched(port,route,payload=None):
            if route=='completion':payload=dict(payload,grammar=grammar)
            return original_call(port,route,payload)
        mp.call=patched
    try:r=cap.infer(model,tokens,case['cap'])
    finally:mp.call=original_call
    return dict(r,correct=score(r['output'],case))
@contextlib.contextmanager
def servers(family,models):
    args=SimpleNamespace(active_pair='Qwen2.5' if family=='qwen25' else 'Qwen3')
    ports={'0.6B':18343,'4B':18344}
    with contextlib.ExitStack() as stack:
        tel=mp.Telemetry(OUT);stack.callback(tel.close)
        cap=mp.Capture(args,tel,ports)
        for model in models:
            cmd=list(metadata['commands'][model]);cmd[cmd.index('--port')+1]=str(ports[model])
            if pairs[family]:cmd[cmd.index('-m')+1]=str(pairs[family][model])
            log=stack.enter_context((OUT/f'{family}_{model}.log').open('a'))
            proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT);stack.callback(mp.stop,proc)
            for _ in range(240):
                if proc.poll() is not None:raise RuntimeError(f'{family}/{model} server failed')
                try:
                    if mp.get(ports[model],'health').get('status')=='ok':break
                except OSError:pass
                time.sleep(.5)
            else:raise RuntimeError('server timeout')
            query(cap,model,data['calibration'][0],'zero')
        yield cap
def screen():
    path=OUT/'screen.jsonl'; past={(r['family'],r['variant'],r['id'],r['model']):r for r in mp.prior(path)}
    def run(cap,family,variant,case,model):
        k=(family,variant,case['id'],model)
        if k not in past:
            r=query(cap,model,case,variant);r.update(family=family,variant=variant,id=case['id'],kind=case['kind'],home_id=case['home_id'])
            mp.append(path,r);past[k]=r
        return past[k]
    cal=data['calibration']; normal=[c for c in cal if c['kind']!='recovery']; rec=[c for c in cal if c['kind']=='recovery']
    for family in pairs:
        with servers(family,['0.6B']) as cap:
            order=normal[:];random.Random(20261210).shuffle(order)
            for variant in ('fewshot','grammar'):
                for i,c in enumerate(order,1):
                    run(cap,family,variant,c,'0.6B')
                    if i%16==0:print('SCREEN',family,variant,i,flush=True)
            if family=='qwen25':
                for i,c in enumerate(rec,1):
                    run(cap,family,'zero',c,'0.6B')
                    if i%16==0:print('GATE',family,'small',i,flush=True)
        if family=='qwen25':
            with servers(family,['4B']) as cap:
                for i,c in enumerate(rec,1):
                    run(cap,family,'zero',c,'4B')
                    if i%16==0:print('GATE',family,'large',i,flush=True)
    summaries=[]
    for family in pairs:
        rows=[(old['calibration',c['id'],'0.6B'],old['calibration',c['id'],'4B']) if family=='qwen3' else (past[family,'zero',c['id'],'0.6B'],past[family,'zero',c['id'],'4B']) for c in rec]
        p,_=ai.home_stat(rows); gain=sum(int(b['correct'])-int(a['correct']) for a,b in rows)
        for v in ('fewshot','grammar'):
            rr=[past[family,v,c['id'],'0.6B'] for c in normal]
            summaries.append(dict(family=family,variant=v,correct=sum(r['correct'] for r in rr),by_kind={k:sum(r['correct'] for r in rr if r['kind']==k) for k in ('routine','query','composite')},median_ms=statistics.median(r['latency_ms'] for r in rr),recovery_gain=gain,cluster_p=p,admitted=gain>0 and p<=.05))
    baseline=[old['calibration',c['id'],'0.6B'] for c in normal]
    eligible=[x for x in summaries if x['admitted']]
    if not eligible:raise RuntimeError('No eligible recovery pair')
    best=max(eligible,key=lambda x:(x['correct'],x['by_kind']['routine'],-x['median_ms']))
    mp.marker(OUT/'screen.done',baseline=dict(correct=sum(r['correct'] for r in baseline),by_kind={k:sum(r['correct'] for r in baseline if r['kind']==k) for k in ('routine','query','composite')}),candidates=summaries,selected=best,selection='calibration only; maximize 48 non-recovery correct, then routine correct, then lower median latency; recovery gate unchanged')
    print('SCREEN_DONE',json.dumps(best),flush=True)
    return best
def evaluate(best):
    family,v=best['family'],best['variant']
    liveout=OUT/'selected';liveout.mkdir(exist_ok=True)
    with servers(family,['0.6B','4B']) as cap:
        ai.query=lambda capture,model,case:query(capture,model,case,v)
        rows,admitted=ai.assess(cap,liveout,data)
        print('HELDOUT_DONE',json.dumps(json.loads((liveout/'e3_1.done').read_text())['accuracy']['evaluation']),flush=True)
        if not admitted:
            mp.marker(OUT/'campaign.done',selected=best,live_skipped='fresh calibration gate failed');return
        sys.path.insert(0,str(ROOT.parent/'ccf_b_20261201'))
        import opportunity as original
        import core
        samples={(mode,model):[(rows['calibration',c['id'],model]['latency_ms']/1000,rows['calibration',c['id'],model]['correct']) for c in data['calibration'] if (c['kind']=='recovery')==(mode=='recovery')] for mode in ('normal','recovery') for model in ai.MODELS}
        profiles=core.profiles(samples)
        reference=statistics.mean(t for mode in ('normal','recovery') for t,_ in samples[mode,'0.6B'])
        cases={c['id']:c for c in data['evaluation']}
        # Frozen original traces. Replay with held-out measured outcomes, not a live result.
        def replay(trace,policy):
            clock=0.;cursor=0;events=[]
            for i,head in enumerate(trace):
                now=max(clock,head['arrived'])
                while cursor<len(trace) and trace[cursor]['arrived']<=now:cursor+=1
                model=original.select('reserve' if policy=='AdaInfer' else policy,head,trace[i+1:cursor],now,[r['arrived'] for r in trace[:cursor]],profiles,{'normal':1.5,'recovery':4.0})[0]
                row=rows['evaluation',head['id'],model];clock=now+row['latency_ms']/1000
                events.append(dict(row,**head,finished_s=clock,dispatch_s=now,response_s=clock-head['arrived'],queue_s=now-head['arrived'],timely=clock<=head['due'],controller_s=0.))
            return ai.summarize(events,core)
        policies=('all_small','slack','AdaInfer')
        replay_rows=[]
        for w in ai.WORKLOADS:
            for seed in ai.SEEDS:
                trace=ai.case_mix(data['evaluation'],w,seed,reference/.7)
                for p in policies:replay_rows.append(dict(workload=w,seed=seed,policy=p,**replay(trace,p)))
        mp.marker(liveout/'replay.done',rows=replay_rows,reference_s=reference,nominal_load=.7,note='Measured-outcome replay, not online validation')
        print('REPLAY_DONE',flush=True)
        # Predefined balanced and bursty workloads, one paired seed each; no policy-specific tuning.
        out=[]
        for i,w in enumerate(('W2','W4')):
            trace=ai.case_mix(data['evaluation'],w,ai.SEEDS[0],reference/.7)
            order=policies[i:]+policies[:i]
            for p in order:
                path=liveout/f'pilot_{w}_{p}.jsonl'
                raw=mp.prior(path)
                if not raw:
                    raw=ai.run_series(cap,cases,trace,p,profiles,admitted,original)
                    path.write_text(''.join(json.dumps(r)+'\n' for r in raw))
                assert len(raw)==len(trace) and [r['id'] for r in raw]==[r['id'] for r in trace]
                summary=dict(workload=w,seed=ai.SEEDS[0],policy=p,**ai.summarize(raw,core))
                out.append(summary);mp.marker(liveout/'pilot.progress',rows=out)
                print('PILOT',w,p,summary['timely_correct'],flush=True)
        mp.marker(OUT/'campaign.done',selected=best,live_rows=out)
if __name__=='__main__':
    try:
        best=screen();evaluate(best)
        print('CAMPAIGN_DONE',flush=True)
    except Exception as e:
        mp.marker(OUT/'campaign.failed',error=str(e),traceback=traceback.format_exc());raise
