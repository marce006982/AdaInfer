"""Paired quality-resource accounting from the published request-level records."""
from pathlib import Path
from collections import Counter
import json,sys,math
def rows(f):
 return [json.loads(l) for l in f.read_text(encoding='utf-8-sig').splitlines() if l.strip()]
def summarize(W):
 cohorts={'Orin principal':[W/'Orin_Verified/pair1_live'],
 'Orin disjoint':[W/'TJSC_Confirmatory'/x for x in ['interleaved_1p37','interleaved_2p11','burst_1p37','burst_2p11']],
 'Thor principal':[W/'Thor_Verified/pair1_live'],
 'RTX5060Ti principal':[W/'RTX5060Ti/alfworld_queue_full_20261201/ccf_b_20261201/desktop_absolute'],
 'RTX5060Ti normalized':[W/'RTX5060Ti/alfworld_queue_full_20261201/ccf_b_20261201/desktop_normalized']}
 out={}
 for name,dirs in cohorts.items():
  agg={k:Counter() for k in ['slack','reserve']};ds=[]
  for d in dirs:
   for f in sorted(d.glob('*_reserve.jsonl')):
    pre=f.name.removesuffix('_reserve.jsonl')
    a={k:rows(d/(pre+'_'+k+'.jsonl')) for k in agg}
    assert len(a['slack'])==len(a['reserve'])==48
    for field in ['id','planned_s','deadline_s']:
     assert [r[field] for r in a['slack']]==[r[field] for r in a['reserve']],(name,pre,field)
    for k,rr in a.items():
     assert all(r['joint']==(r['correct'] and r['timely']) and r['timely']==(r['completed_s']<=r['arrived_s']+r['deadline_s']) for r in rr)
     agg[k].update(n=len(rr),joint=sum(r['joint'] for r in rr),large=sum(r['model']=='4B' for r in rr),service=sum(r['service_s'] for r in rr))
    ds.append(sum(r['joint'] for r in a['reserve'])-sum(r['joint'] for r in a['slack']))
  assert len(ds)==(4 if name.endswith('normalized') else 8)
  out[name]={'metrics':{k:dict(v) for k,v in agg.items()},'block_deltas':ds}
 def pool(names):
  a={k:Counter() for k in ['slack','reserve']}
  for name in names:
   for k in a:a[k].update(out[name]['metrics'][k])
  return {k:dict(v) for k,v in a.items()}
 return {'conditions':out,'orin_pool':pool(['Orin principal','Orin disjoint']),'all_pool':pool(list(out)), 'scope':'All matched Qwen-pair online next-action conditions; descriptive pooling by request position, not independent samples or an estimate of a deployment mixture. Service is measured cumulative worker service time, not energy or end-to-end latency.'}
def compare(a,b):
 if isinstance(a,dict):
  assert a.keys()==b.keys()
  for k in a:compare(a[k],b[k])
 elif isinstance(a,list):assert a==b
 elif isinstance(a,(int,float)):assert math.isclose(a,b,abs_tol=1e-8,rel_tol=1e-10)
 else:assert a==b
if __name__=='__main__':
 here=Path(__file__).resolve().parent
 W=here/'records' if (here/'records').is_dir() else here
 a=summarize(W)
 expected=W/'joint_resource_summary.json'
 if expected.exists():compare(a,json.loads(expected.read_text(encoding='utf-8')))
 elif W==here:expected.write_text(json.dumps(a,indent=2)+'\n',encoding='utf-8')
 else:raise FileNotFoundError(expected)
 print(json.dumps(a,indent=2));print('JOINT_RESOURCE_VERIFIED')
