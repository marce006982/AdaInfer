from pathlib import Path
import os,sys,json,hashlib,collections,statistics,math,random
from bisect import bisect_right
from itertools import product
T=Path(__file__).resolve().parent
W=T/'records'
P=W/'TJSC_Confirmatory'
R=T/'replay'
sys.path.insert(0,str(R/'ccf_b_20261201'))
sys.path.insert(0,str(R/'TJSC_Confirmatory'))
sys.path.insert(0,str(R))
import core,opportunity as opp
from tune_and_ablate import tune_select
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def lines(p):return [json.loads(l) for l in p.read_text(encoding='utf-8-sig').splitlines() if l.strip()]
def check_manifest(p):
 for line in p.read_text().splitlines():
  h,n=line.split(None,1)
  assert hashlib.sha256((p.parent/n.strip()).read_bytes()).hexdigest()==h,n

cases={c['id']:c for c in load(P/'independent_cases.json')}
assert len(cases)==48 and len({c['source_sha256'] for c in cases.values()})==24
for f in [W/'Orin_Verified'/'alfworld_budget_pilot_20261201'/'cases.json',W/'Orin_Verified'/'stability_independent_20261201'/'independent_cases.json']:
 assert not ({c['source_sha256'] for c in cases.values()} & {c['source_sha256'] for c in load(f)})
cal,outcomes,samples=core.pilot()
profile=core.profiles(samples)
q_l=profile['recovery','4B'].p90;q_s=profile['normal','0.6B'].p90
tuned=load(P/'tuned_static.json')['conditions']
sumrows=load(P/'summary.json'); assert len(sumrows)==56
cells={}; agg=collections.defaultdict(collections.Counter); block=collections.defaultdict(dict)
for row in sumrows:
 pattern,gap,seed,pol=[row[k] for k in ['pattern','gap','seed','policy']]
 tag=f"{pattern}_{str(gap).replace('.','p')}"
 folder=P/tag
 name=f"{gap}_{row['scale']}_{pattern}_{seed}_{pol}.jsonl"
 a=lines(folder/name)
 plan=next(r for r in load(folder/'plan.json') if all(r[k]==row[k] for k in ['pattern','gap','seed','policy','scale']))
 assert len(a)==row['n']==48
 assert [r['id'] for r in a]==[r['id'] for r in plan['trace']]
 assert all(r['id'] in cases for r in a)
 arrivals=[r['arrived_s'] for r in a]
 assert arrivals==sorted(arrivals)
 diag=collections.Counter(); residuals=[]; budgets=[]
 for j,r in enumerate(a):
  c=cases[r['id']]
  assert r['mode']==c['mode']
  assert r['correct']==(core.action(r['raw'],c['choices']) in c['accepted'])
  assert r['timely']==(r['completed_s']<=r['arrived_s']+r['deadline_s'])
  assert r['joint']==(r['correct'] and r['timely'])
  now=r['decision_s']; n=bisect_right(arrivals,now)
  assert n==r['seen_arrivals']==j+r['queue_depth']
  visible=[dict(x,due=x['arrived_s']+x['deadline_s']) for x in a[j:n]]
  head,waiting=visible[0],visible[1:];hist=arrivals[:n]
  if pol=='tuned_static':
   m=tune_select(head,waiting,now,hist,profile,core.DEADLINES,tuned[f'{pattern}/{gap}']['alpha'])
  else:
   m,_=opp.select(pol,head,waiting,now,hist,profile,core.DEADLINES)
  assert r['model']==m,(name,j,m,r['model'])
  if pol=='reserve' and r['mode']=='recovery':
   diag['recovery']+=1
   if m=='4B':diag['admitted']+=1
   elif head['due']-now<q_l:diag['head_infeasible']+=1
   elif len(hist)<2:diag['warm_start']+=1
   else:
    normal=next((x for x in waiting if x['mode']=='normal'),None)
    gaps=[y-x for x,y in zip(hist,hist[1:]) if y>x]
    residuals_i=[g-(now-hist[-1]) for g in gaps if g>=now-hist[-1]]
    residual=statistics.median(residuals_i) if residuals_i else 0.
    b=normal['due']-now if normal else residual+core.DEADLINES['normal']
    assert b<q_l+q_s
    diag['queue_reject' if normal else 'forecast_reject']+=1
    residuals.append(residual);budgets.append(b)
 met=core.metrics(a)
 assert all(met[k]==row[k] for k in ['n','joint','correct','timely','large'])
 by={m:sum(r['mode']==m and r['joint'] for r in a) for m in core.MODES}
 assert all(by[m]==row['by_mode'][m]['joint'] for m in by)
 rec={'n':len(a),'joint':met['joint'],'large':met['large'],'correct':met['correct'],'timely':met['timely'],'normal':by['normal'],'recovery':by['recovery'],'service_s':met['service_sum_s'],'diag':dict(diag),'rejection_budget_s':budgets}
 key=f'{pattern}/{gap}';cells.setdefault(key,{}).setdefault(pol,[]).append(rec)
 block[pattern,gap,seed][pol]=met['joint']
 agg[pol].update({k:v for k,v in rec.items() if isinstance(v,(int,float))})
print('FRESH_ALL_DECISIONS_LABELS_HASHES_VERIFIED',sum(v['n'] for v in agg.values()),'q',q_l,q_s,flush=True)
for key,a in cells.items():
 print(key,[(p,sum(x['joint'] for x in v),sum(x['large'] for x in v)) for p,v in a.items()], 'DIAG', [r['diag'] for r in a['reserve']],flush=True)
for p,v in agg.items():print('AGG',p,dict(v),flush=True)
drift=load(P/'drift_replay.json')
assert len(drift['rows'])==8
for pol in drift['rows'][0]['metrics']:
 ds=[r['metrics']['reserve']['joint']-r['metrics'][pol]['joint'] for r in drift['rows']]
 assert abs(sum(ds)/4608*100-drift['stats'][pol]['mean_pp'])<1e-9
# Independently evaluate mixed request proportions using measured outcomes, group-disjoint profiles.
# 12 positions per trace, balanced counts at 50%; sampling with replacement is unnecessary: cycle shuffled pools.
groups=load(W/'scan_summary.json')['groups']; mixes=(2,4,6,8,10)
totals=collections.defaultdict(collections.Counter)
def mix_trace(tests,pattern,gap,seed,nrec):
 rng=random.Random(seed);pools={m:sorted(k for k,c in tests.items() if c['mode']==m) for m in core.MODES}
 for pool in pools.values():rng.shuffle(pool)
 # Random ordering vs clustered recovery: isolate fraction, not model outcomes.
 if pattern=='interleaved':
  # evenly distribute recovery requests, phase determined by seed.
  types=['recovery' if (i+1)*nrec//12>i*nrec//12 else 'normal' for i in range(12)]
 else:
  types=['recovery']*nrec+['normal']*(12-nrec)
 shift=seed%12;types=types[shift:]+types[:shift]
 gaps=[rng.uniform(.85,1.15) for _ in range(11)];factor=gap/statistics.mean(gaps);t=0;count=collections.Counter();result=[]
 for i,m in enumerate(types):
  k=pools[m][count[m]%len(pools[m])];count[m]+=1
  if i:t+=gaps[i-1]*factor
  result.append({'id':k,'mode':m,'offset_s':t,'deadline_s':core.DEADLINES[m]})
 return result
for fold in range(4):
 held=set(groups[fold*6:fold*6+6]);train={k:v for k,v in cal.items() if v['source'].split('/')[0] not in held};tests={k:v for k,v in cal.items() if k not in train}
 assert len(train)==36 and len(tests)==12
 prof=core.profiles({(m,k):[outcomes[i,k] for i,c in train.items() if c['mode']==m] for m in core.MODES for k in core.MODELS})
 for pat,gap,nrec,seed in product(core.PATTERNS,(1.37,2.11),mixes,range(2026120301,2026120313)):
  trace=mix_trace(tests,pat,gap,seed,nrec)
  for pol in opp.POLICIES:
   totals[pat,gap,nrec,pol].update(opp.replay(trace,pol,prof,outcomes,core.DEADLINES))
rows=[]
for pat,gap,nrec in product(core.PATTERNS,(1.37,2.11),mixes):
 a={p:dict(totals[pat,gap,nrec,p]) for p in opp.POLICIES}
 assert all(r['n']==576 for r in a.values())
 rows.append({'pattern':pat,'gap':gap,'recovery_count':nrec,'metrics':a})
mix={'protocol':'Development-only four group-disjoint folds; 12 positions per trace; 12 fresh seeds; five recovery fractions; cyclic sampling within held-out class if count exceeds six; evenly spaced or one cyclic recovery burst; 2 gaps; all eight policies; measured replay.', 'rows':rows}
for nrec in mixes:
 print('MIX',nrec,[(pol,sum(r['metrics'][pol]['joint'] for r in rows if r['recovery_count']==nrec)) for pol in ['all_small','slack','h4','observed_only','opportunity','reserve']],flush=True)
ref=load(W/'TJSC_review_evidence.json')
assert mix==load(P/'mix_replay.json')==ref['mix']
assert drift['stats']==ref['drift']
for pol,v in agg.items():
 for k,x in v.items():
  assert math.isclose(x,ref['fresh']['aggregates'][pol][k],rel_tol=1e-10,abs_tol=1e-10),(pol,k,x)
for key,a in cells.items():
 for pol,rs in a.items():
  for x,y in zip(rs,ref['fresh']['cells'][key][pol]):
   assert x['diag']==y['diag'] and x['joint']==y['joint'] and x['large']==y['large']
print('ALL_EXTENDED_CHECKS_PASSED',flush=True)
