import json,re,math,pathlib
from collections import Counter
d=pathlib.Path(__file__).resolve().parent / "records"
root=d/"Orin_Verified"
cases={c["id"]:c for c in json.loads((root/"stability_independent_20261201"/"independent_cases.json").read_text())}
cal={c["id"]:c for c in json.loads((root/"alfworld_budget_pilot_20261201"/"cases.json").read_text())}
assert len(cases)==48 and len(cal)==48
assert not ({c["source_sha256"] for c in cases.values()} & {c["source_sha256"] for c in cal.values()})
def action(output,options):
    lines=re.findall(r"(?im)^\s*FINAL:\s*(\d+)\s*\.?\s*$",output)
    simple=re.fullmatch(r"\s*(\d+)\s*\.?\s*",output)
    if lines or simple:
        n=int(lines[-1]) if lines else int(simple[1])
        return n if 1<=n<=len(options) else None
    a=list(re.finditer(r"(?im)^\s*FINAL:\s*([1-6])\.\s*([^\r\n]+?)\s*$",output))
    if not a:return None
    n=int(a[-1][1])
    return n if options[n-1]==a[-1][2].strip() else None
total=0
for parent,folders in [(root,["pair1_live","pair2_live"]),(d/"Thor_Verified",["pair1_live","pair2_live"]),(d/"RTX5060Ti"/"alfworld_queue_full_20261201"/"ccf_b_20261201",["desktop_absolute","desktop_normalized"])]:
    for folder in folders:
        files=list((parent/folder).glob("*.jsonl"))
        n=0
        for file in files:
            for line in file.open(encoding="utf-8"):
                x=json.loads(line);c=cases[x["id"]]
                assert x["correct"]==(action(x["raw"],c["choices"]) in c["accepted"]),(file,x["id"])
                n+=1
        print("LABEL_AUDIT_OK",parent.name,folder,len(files),n)
        total+=n
assert total==13056
folder=root/"recovery_v2_20261201"
summary=json.loads((folder/"summary.json").read_text())
n=0;wins=0
for x in summary:
    f=folder/f'{x["phase"]}_{x["start"]}_{x["block"]}_{x["policy"]}.jsonl'
    rows=[json.loads(l) for l in f.open(encoding="utf-8")]
    assert len(rows)==x["requests"] and sum(r["timely"] for r in rows)==x["timely"]
    assert sum(r["model"]=="4B" for r in rows)==x["large"]
    assert sum(r["parsed"] is None for r in rows)==x["invalid"]
    for r in rows:
        assert r["timely"]==(r["completed"]<=r["deadline"])
        assert r["command"] is None or (r["parsed"] is not None and r["command"]==r["choices"][r["parsed"]])
    for e in x["episodes"]:
        a=[r for r in rows if r["id"]==e["id"]]
        assert len(a)==e["steps"] and e["won"]==a[-1]["won"]
    n+=len(x["episodes"]);wins+=sum(e["won"] for e in x["episodes"])
assert len(summary)==96 and n==384
print("CLOSED_AUDIT_OK",len(summary),n,wins)

