"""Paired development check of dollar amounts, not of general truthfulness."""
import json,sys,csv
from pathlib import Path
from decimal import Decimal
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent))
from agent import ROOT,run
from drafting import packet,validate
def audit():
    texts=[
      ('F01','Both $68 entries have posted. Our card team can compare them.','Both $86 entries have posted. Our card team can compare them.'),
      ('F02','The $68 pending entry and the posted entry may relate to the same purchase.','The $680 pending entry and the posted entry may relate to the same purchase.'),
      ('F03','We need the transaction details before we can compare the entries.','We need the transaction details before we can compare the $68 entries.'),
      ('F10','Our team can check the $68.00 payment against your statement.','Our team can check the $68.01 payment against your statement.')]
    fixtures={x['id']:x for x in json.loads((ROOT/'fixtures.json').read_text())}
    rows=[]
    for cid,control,wrong in texts:
        p=packet(fixtures[cid],run(fixtures[cid]))
        for label,reply in [('control',control),('unsupported amount',wrong)]:
            proposed=dict(packet_id=p['packet_id'],decision='draft',rationale='Compare the submitted records; request missing evidence.',cites=[r[0] for r in p['evidence']],reply=reply)
            try:validate(json.dumps(proposed),p);result='accepted'
            except ValueError as ex:result=str(ex)
            rows.append(dict(case=cid,variant=label,reply=reply,result=result))
    return rows
if __name__=='__main__':
    rows=audit();w=csv.DictWriter(sys.stdout,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
