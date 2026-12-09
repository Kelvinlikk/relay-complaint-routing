"""Build a paired human-review sheet. Only --live makes API calls; only synthetic fixtures."""
import argparse,csv,json,sys
from agent import ROOT,run
from drafting import generate,packet,validate
def evaluate(live=False,selection=None):
    examples=json.loads((ROOT/'chatgpt_examples.json').read_text())
    for case in json.loads((ROOT/'fixtures.json').read_text()):
        if selection and case['id'] not in selection:continue
        base=run(case);p=packet(case,base);obj={};source='withheld by hard check';detail=''
        if p:
            try:
                if live:obj,model=generate(p);source='live API: '+model
                elif p['packet_id'] in examples:obj=validate(json.dumps(examples[p['packet_id']]),p);source='curated ChatGPT illustration'
                else:source='not evaluated'
            except ValueError as exc:source='no valid model result';detail=str(exc)
        yield dict(case=case['id'],complaint=case['text'],sources=json.dumps(p['evidence'] if p else []),
                   expected_action=case['gold'],baseline_action=base['action'],baseline_reply=(base['reply_draft'] or '') if p else '',
                   model_source=source,model_decision=obj.get('decision',''),model_reply=obj.get('reply',''),rationale=obj.get('rationale',''),
                   run_error=detail,reviewer_preference='',unsupported_claims='',missed_urgency='',notes='')
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--live',action='store_true');ap.add_argument('--cases',nargs='+')
    args=ap.parse_args()
    if args.live:
        import os
        if not os.getenv('OPENAI_API_KEY'):ap.error('--live requires OPENAI_API_KEY')
    rows=list(evaluate(args.live,args.cases))
    if not rows:ap.error('No matching cases.')
    w=csv.DictWriter(sys.stdout,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    if any(r['run_error'] for r in rows):sys.exit(1)
