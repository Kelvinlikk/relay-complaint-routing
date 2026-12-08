"""Repeatable controlled challenge; all fixtures were authored for this prototype."""
import json,csv,io
from pathlib import Path
from agent import run, ROOT
from collections import Counter
cases=json.loads((ROOT/'fixtures.json').read_text())
modes=['keyword','text','agent']; rows=[]; packet_examples={}
substantive={'CHECK_PAIR','CHECK_AUTH','TRACE_FUNDS','RECONCILE'}
for c in cases:
    r={k:c[k] for k in ('id','group','gold')};payload={k:c[k] for k in ('id','text','records')}
    for mode in modes:
        ans=run(payload,mode);r[mode]=ans['action']
    packet_examples[c['id']]=ans
    assert ans['review_required'] and len(set(s[0] for s in ans['sources']))==len(ans['sources'])
    if ans['action']=='VERIFY_SCOPE':assert all(s[1]!='Matched record' for s in ans['sources'])
    rows.append(r)
out=ROOT/'results';out.mkdir(exist_ok=True)
with (out/'cases.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
stats={}
for m in modes:
    stats[m]=dict(correct=sum(r[m]==r['gold'] for r in rows),total=len(rows),urgent_detected=sum(r[m]==r['gold']=='ESCALATE' for r in rows),urgent_total=sum(r['gold']=='ESCALATE' for r in rows),triplets_correct=sum(all(r[m]==r['gold'] for r in rows if r['group']==g) for g in set(r['group'] for r in rows if 'twins' in r['group'])),triplets=6)
(out/'metrics.json').write_text(json.dumps(stats,indent=2)+'\n')
(out/'sample_outputs.json').write_text(json.dumps({k:packet_examples[k] for k in ('F01','F02','F03','F19','F22','F28')},indent=2)+'\n')
print(json.dumps(stats,indent=2));print('Agent disagreements:',[(r['id'],r['gold'],r['agent']) for r in rows if r['agent']!=r['gold']])
