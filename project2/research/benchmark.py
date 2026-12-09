"""Run from project2 with python research/benchmark.py [--csv PATH]."""
import argparse,collections,csv,hashlib,io,json,random,sys,urllib.request
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent))
from agent import run,retrieve
from drafting import packet,validate
REV='57ec275d8078af65b7731c2a98be812d844a6d6b'
URL=f'https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/{REV}/banking_data/test.csv'
BLOB='799687a8367359432985b8b13d85a2baf73f92dd'
POS='transaction_charged_twice'
NEAR=[POS,'pending_card_payment','card_payment_fee_charged','card_payment_not_recognised']
def source(path):
    b=Path(path).read_bytes() if path else urllib.request.urlopen(URL,timeout=40).read()
    if hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()!=BLOB:raise ValueError('Input does not match the pinned test CSV.')
    return list(csv.DictReader(io.StringIO(b.decode('utf8'),newline='')))
def output(name,rows):
    with (HERE/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
def run_benchmark(rows):
    groups=collections.defaultdict(list); counts=collections.defaultdict(collections.Counter)
    for row in rows:
        raw=row['text']; cat=row['category']; groups[cat].append(raw); desk,_=retrieve(raw);counts[cat][desk]+=1
    output('scope_by_intent.csv',[dict(intent=k,expected_card=k==POS,selected_card=v['CARD'],selected_home=v['HOME'],general=v['GENERAL'],n=sum(v.values())) for k,v in sorted(counts.items())])
    t=counts[POS]['CARD'];fp=sum(v['CARD'] for k,v in counts.items() if k!=POS)
    print('All 77 intents: card retrieval TP, FN, FP, TN:',t,40-t,fp,3040-fp)
    # Fixed, balanced diagnostic sample; hashed ranking avoids disposition-based selection.
    sample=[]
    for k in NEAR:
        sample.extend((k,v) for v in sorted(groups[k],key=lambda s:hashlib.sha256(('relay-scope-v1|'+s).encode()).hexdigest())[:6])
    random.Random(15071).shuffle(sample)
    return [(f'B{i:02d}',k,t) for i,(k,t) in enumerate(sample,1)]
def packets(sample):
    result={}
    for cid,k,t in sample:
        case=dict(id=cid,text=t,records=[]);r=run(case);p=packet(case,r)
        result[cid]=p
    return result
def score(sample,payload,answers):
    rows=[]
    for cid,k,_ in sample:
        p=payload[cid];gold=k==POS
        if p:
            d=validate(json.dumps(answers[cid]),p)
            base=p['provisional_action']=='GET_RECORD' and p['evidence'][-1][2].startswith('CARD-02')
            pred=d['decision']=='draft'
        else:base=pred=False
        rows.append(dict(case_id=cid,intent=k,duplicate_scope_target=gold,template_card_path=base,model_drafts=pred,
                         template_matches_target=(gold==base),model_matches_target=(gold==pred)))
    output('draft_scope_scores.csv',rows)
    for col in ['template_card_path','model_drafts']:
        print(col,{k:sum((r['duplicate_scope_target'],r[col])==v for r in rows) for k,v in [('tp',(True,True)),('fn',(True,False)),('fp',(False,True)),('tn',(False,False))]})
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--csv');ap.add_argument('--export-packets',type=Path);args=ap.parse_args()
    s=run_benchmark(source(args.csv));p=packets(s)
    if args.export_packets:args.export_packets.write_text(json.dumps(p,indent=2))
    if (HERE/'saved_run.json').exists():score(s,p,json.loads((HERE/'saved_run.json').read_text()))
