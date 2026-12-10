"""Offline integrity and result checks; no inference, model downloads or network required."""
from pathlib import Path
import subprocess,sys,json,hashlib
T=Path(__file__).resolve().parent
for line in (T/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
    h,p=line.split('  ',1)
    assert hashlib.sha256((T/p).read_bytes()).hexdigest()==h,p
print('SHA256_OK',flush=True)
for name in ['verify_aggregates.py','verify_labels.py']:
    subprocess.run([sys.executable,'-B',str(T/name)],check=True)
R=T/'records'
g=json.loads((R/'TJSC_Confirmatory'/'ablation_grid.json').read_text(encoding='utf-8-sig'))
s=json.loads((R/'scan_summary.json').read_text(encoding='utf-8-sig'))
assert len(g['rows'])==len(s['rows'])==84
for a,b in zip(g['rows'],s['rows']):
    assert all(a[k]==b[k] for k in ('pattern','gap','deadline_scale','metrics'))
    assert a['variants']['reserve_p90']['joint']==b['metrics']['reserve']['joint']
    assert a['variants']['reserve_p90']['large']==b['metrics']['reserve']['large']
for k in ['queue_only','history_only','reserve_p90']:
    n=sum(r['variants'][k]['n'] for r in g['rows'])
    j=sum(r['variants'][k]['joint'] for r in g['rows'])
    print(k,j,n,100*j/n)
for device,expected in [('Orin_Verified',(9,5,128,119)),('Thor_Verified',(10,3,132,121))]:
    root=R/device
    rows=[json.loads(l) for l in (root/'pair2_calibration'/'observations.jsonl').read_text(encoding='utf-8').splitlines()]
    small=sum(x['mode']=='recovery' and x['model']=='0.6B' and x['correct'] for x in rows)
    large=sum(x['mode']=='recovery' and x['model']=='4B' and x['correct'] for x in rows)
    def count(policy):
        a=[json.loads(l) for f in (root/'pair2_live').glob('*_'+policy+'.jsonl') for l in f.read_text(encoding='utf-8').splitlines()]
        assert len(a)==192
        return sum(x['joint'] for x in a)
    assert (small,large,count('all_small'),count('reserve'))==expected
    assert small>large
print('ABLATION_AND_ADMISSION_OK')
subprocess.run([sys.executable,'-B',str(T/'replay'/'ccf_b_20261201'/'opportunity.py')],check=True)
print('ALL_CHECKS_PASSED')
