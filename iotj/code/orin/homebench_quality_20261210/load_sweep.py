import sys,json,statistics as st,collections,hashlib,csv
from pathlib import Path
P=Path(__file__).resolve().parent;ROOT=P.parent
sys.path[:0]=[str(ROOT),str(ROOT.parent),str(ROOT.parent/'ccf_b_20261201')]
import measure_aiot as ai,measure_phases as mp,core,opportunity as op
assert hashlib.sha256((ROOT/'aiot_cases.json').read_bytes()).hexdigest()==ai.DATASET_SHA256
D=json.loads((ROOT/'aiot_cases.json').read_text())
rows={(r['role'],r['id'],r['model']):r for r in ai.prior(P/'selected/e3_1.jsonl')}
assert len(rows)==576
assert json.loads((P/'selected/e3_1.done').read_text())['recovery_gate']
samples={(mode,m):[(rows['calibration',c['id'],m]['latency_ms']/1000,rows['calibration',c['id'],m]['correct']) for c in D['calibration'] if (c['kind']=='recovery')==(mode=='recovery')] for mode in ('normal','recovery') for m in ai.MODELS}
profiles=core.profiles(samples); ref=st.mean(t for mode in ('normal','recovery') for t,_ in samples[mode,'0.6B'])
old=json.loads((P/'selected/replay.done').read_text()); assert abs(ref-old['reference_s'])<1e-12
policies=('all_small','slack','AdaInfer'); out=[]
for load in [i/10 for i in range(3,10)]:
 for w in ai.WORKLOADS:
  for seed in ai.SEEDS:
   trace=ai.case_mix(D['evaluation'],w,seed,ref/load)
   for p in policies:
    clock=0.;cursor=0;events=[]
    for i,h in enumerate(trace):
     now=max(clock,h['arrived'])
     while cursor<len(trace) and trace[cursor]['arrived']<=now:cursor+=1
     m=op.select('reserve' if p=='AdaInfer' else p,h,trace[i+1:cursor],now,[r['arrived'] for r in trace[:cursor]],profiles,{'normal':1.5,'recovery':4.0})[0]
     r=rows['evaluation',h['id'],m];clock=now+r['latency_ms']/1000
     events.append(dict(r,**h,finished_s=clock,dispatch_s=now,response_s=clock-h['arrived'],queue_s=now-h['arrived'],timely=clock<=h['due'],controller_s=0.))
    summary=ai.summarize(events,core)
    out.append(dict(load=load,workload=w,seed=seed,policy=p,offered_service_ratio=summary['total_worker_s']/(trace[-1]['arrived']+ref/load),timely_by_kind={k:sum(r['correct'] and r['timely'] for r in events if r['kind']==k) for k in ai.DEADLINES},**summary))
assert len(out)==252
oldmap={(r['workload'],r['seed'],r['policy']):r for r in old['rows']}
for r in out:
 if r['load']==.7:
  prev=oldmap[r['workload'],r['seed'],r['policy']]
  assert all(r[k]==prev[k] for k in ('timely_correct','large_calls','by_kind','total_worker_s','response_s'))
summary=[]
for load in [i/10 for i in range(3,10)]:
 for w in ['all',*ai.WORKLOADS]:
  a=[r for r in out if r['load']==load and (w=='all' or r['workload']==w)]
  g={p:[r for r in a if r['policy']==p] for p in policies}
  result={p:dict(J=100*st.mean(r['timely_correct'] for r in g[p]),routine_miss=100*sum(r['by_kind']['routine']['n']*r['by_kind']['routine']['deadline_miss'] for r in g[p])/sum(r['by_kind']['routine']['n'] for r in g[p]),large_calls=sum(r['large_calls'] for r in g[p]),offered_service_ratio=st.mean(r['offered_service_ratio'] for r in g[p]),timely_by_kind={k:sum(r['timely_by_kind'][k] for r in g[p]) for k in ai.DEADLINES}) for p in policies}
  paired={(r['workload'],r['seed'],r['policy']):r['timely_correct'] for r in a}
  result['paired_wins']={p:sum(r['timely_correct']>paired[r['workload'],r['seed'],p] for r in g['AdaInfer']) for p in ('all_small','slack')}
  summary.append(dict(load=load,workload=w,**result))
mp.marker(P/'selected/load_sweep.done',reference_s=ref,loads=[i/10 for i in range(3,10)],rows=out,summary=summary,note='All seven load levels; frozen measured outcomes and original routing policies. .7 exact match checked. Offered service ratio is demand / arrival-window duration, not measured GPU utilization.')
with (P/'selected/load_sweep_summary.csv').open('w') as f:
 writer=csv.writer(f);writer.writerow(['load','workload','policy','J_pct','routine_miss_pct','large_calls','offered_service_ratio','routine_TC','query_TC','composite_TC','recovery_TC'])
 for r in summary:
  for p in policies:
   q=r[p];writer.writerow([r['load'],r['workload'],p,q['J'],q['routine_miss'],q['large_calls'],q['offered_service_ratio'],*q['timely_by_kind'].values()])
print('SWEEP_COMPLETE',len(out),'runs',len(out)*128,'request positions, .7 exact match')
for r in summary:
 if r['workload']=='all':
  print('ALL',r['load'],[(p,round(r[p]['J'],3),round(r[p]['routine_miss'],3),r[p]['large_calls'],round(r[p]['offered_service_ratio'],3)) for p in policies],r['paired_wins'])
for r in summary:
 if r['workload']!='all':print('MIX',r['load'],r['workload'],*[round(r[p]['J'],3) for p in policies])
live=json.loads((P/'campaign.done').read_text())['live_rows'];assert len(live)==6
for r in live:print('LIVE',r['workload'],r['policy'],r['timely_correct'],r['by_kind']['routine']['deadline_miss'],r['large_calls'])
for p in policies:
 a=[r for r in live if r['policy']==p];print('LIVE_POOLED',p,100*st.mean(r['timely_correct'] for r in a),100*st.mean(r['by_kind']['routine']['deadline_miss'] for r in a),sum(r['large_calls'] for r in a))
todo=ROOT/'TODO.md';t=todo.read_text();t=t.replace('- [ ] HomeBench quality pilot:', '- [x] HomeBench quality pilot:');t+='\n- [x] HomeBench Qwen2.5 load sensitivity: seven load levels, 252 replay runs, exact 0.7 reproduction; online pilot 6/6 complete. See homebench_quality_20261210/selected/load_sweep.done.\n';todo.write_text(t)
