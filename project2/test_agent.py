import unittest,json,io
from unittest.mock import patch
from agent import run,ROOT
class CaseTests(unittest.TestCase):
 def setUp(self):self.c=json.loads((ROOT/'example.json').read_text())
 def test_scope(self):
    self.c['records'][1]['case']='OTHER';r=run(self.c)
    self.assertEqual(r['action'],'VERIFY_SCOPE');self.assertNotIn('TX7',r['note'])
 def test_duplicate_refs(self):
    self.c['records'][1]['ref']=self.c['records'][0]['ref'];self.assertEqual(run(self.c)['action'],'GET_RECORD')
 def test_origin(self):
    r=run(self.c);self.assertIn('Customer statement [N1]',r['note']);self.assertTrue(r['review_required'])
 def test_provider_contract(self):
    for obj,expected in [({'order':['R2','R1','N1'],'question':'Can the reviewer match both records?','cites':['R1','R2']},True),({'order':['N1','R1','R2'],'question':'Unknown?','cites':['R9']},False)]:
     payload=io.BytesIO(json.dumps({'response':json.dumps(obj)}).encode())
     with patch('agent.urllib.request.urlopen',return_value=payload): r=run(self.c,model='test-stub')
     self.assertEqual(r['analyst_question'] is not None,expected);self.assertEqual(r['action'],'CHECK_AUTH')
 def test_external_draft(self):
    r=run(self.c);self.assertIn('purchase date',r['reply_draft']);self.assertNotIn('TX7',r['reply_draft'])
    self.c['text']='I need help with identity theft.';self.assertIsNone(run(self.c)['reply_draft'])
 def test_model_outage(self):
    with patch('agent.urllib.request.urlopen',side_effect=OSError()):r=run(self.c,model='stub')
    self.assertIn('fallback',r['renderer']);self.assertEqual(r['action'],'CHECK_AUTH')
if __name__=='__main__':unittest.main()
