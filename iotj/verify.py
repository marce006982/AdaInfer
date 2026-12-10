from pathlib import Path
import collections, hashlib, json, math
root=Path(__file__).resolve().parent
d=root/'records/orin/homebench_quality_20261210/confirmatory_load05'
groups=collections.defaultdict(lambda:[0,0,0,0])
for f in d.glob('*.json'):
 x=json.loads(f.read_text(encoding='utf-8'))
 if 'policy' not in x or 'timely_correct' not in x:continue
 kind='foreground' if f.name.startswith('foreground_') else 'mixed'
 if f.name.startswith('foreground_F0_'):continue
 key=(kind,x.get('nominal_load'),x['policy'])
 v=groups[key];v[0]+=x['n'];v[1]+=round(x['timely_correct']*x['n']);v[2]+=x['large_calls'];v[3]+=1
for k,v in sorted(groups.items(),key=lambda q:str(q[0])):print(k,v,round(v[1]/v[0]*100,2))
expected={('mixed',0.5,'AdaInfer'):(1536,861,281,12),('mixed',0.5,'all_small'):(1536,775,0,12),('mixed',0.5,'slack'):(1536,803,365,12),('foreground',0.5,'AdaInfer'):(768,403,74,12)}
for k,v in expected.items():assert groups[k]==list(v),(k,groups[k],v)
for l in (root/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
 h,p=l.split('  ',1);assert hashlib.sha256((root/p).read_bytes()).hexdigest()==h,p
print('IOTJ_HASH_AND_PRIMARY_RATE_CHECKS_PASSED')

