import io,json,os,unittest
from unittest.mock import patch
import app
from agent import run
from drafting import packet,validate,generate,prompt
class DraftTests(unittest.TestCase):
    def setUp(self):
        self.c=app.cases['F02'];self.p=packet(self.c,run(self.c));self.d=app.examples[self.p['packet_id']]
    def test_records_change_same_complaint(self):
        self.assertEqual(app.cases['F01']['text'],self.c['text'])
        self.assertIn('still pending',self.d['reply'])
        self.assertNotIn('pending',app.examples[packet(app.cases['F01'],run(app.cases['F01']))['packet_id']]['reply'])
    def test_full_text_and_no_labels(self):
        c=dict(self.c,text='train ticket '+('a '*200)+'selling my home at dawn')
        p=packet(c,run(c));self.assertIn(c['text'],prompt(p));self.assertNotIn('gold',p)
        with self.assertRaises(ValueError):validate(json.dumps(self.d),p)
    def test_scope_checked_even_when_desk_is_unknown(self):
        c=dict(self.c,text='Hello',records=[dict(self.c['records'][0],case='other')])
        self.assertIsNone(packet(c,run(c)))
    def test_hard_stop(self):
        with patch('app.generate') as f:
            page=app.render('F02','My card is involved in identity theft','api');f.assert_not_called()
            self.assertNotIn('Generate with OpenAI API',page);self.assertNotIn('TX7',page)
    def test_mismatch_rejections(self):
        for change in [dict(cites=['N1','P1','R9']),dict(decision='escalate'),dict(reply='We will refund your card.'),dict(packet_id='wrong')]:
            with self.subTest(change=change), self.assertRaises(ValueError):validate(json.dumps(dict(self.d,**change)),self.p)
    def test_manual_and_recorded_labels(self):
        self.assertIn('Manually imported',app.render('F02',self.c['text'],'paste',json.dumps(self.d)))
        s=app.render('F22',app.cases['F22']['text'],'example');self.assertIn('Recorded ChatGPT',s);self.assertIn('Draft withheld. Human review',s)
    def test_api_contract_and_unavailable(self):
        payload={'status':'completed','model':'example-model','output':[{'type':'message','content':[{'type':'output_text','text':json.dumps(self.d)}]}]}
        with patch.dict(os.environ,{'OPENAI_API_KEY':'dummy'}), patch('drafting.urllib.request.urlopen',return_value=io.BytesIO(json.dumps(payload).encode())) as f:
            self.assertEqual(generate(self.p),(self.d,'example-model'));body=json.loads(f.call_args.args[0].data)
            self.assertFalse(body['store']);self.assertEqual(json.loads(body['input'])['packet_id'],self.p['packet_id'])
        with patch.dict(os.environ,{'OPENAI_API_KEY':''}):
            page=app.render('F02',self.c['text'],'api');self.assertIn('No OpenAI API key',page);self.assertNotIn('Live OpenAI API ·',page)
