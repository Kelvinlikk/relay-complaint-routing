"""Local, synthetic-data-only demo. Real API calls require an explicit button press."""
import html,json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs
from agent import ROOT,run
from drafting import packet,prompt,validate,generate
cases={c['id']:c for c in json.loads((ROOT/'fixtures.json').read_text())}
examples=json.loads((ROOT/'chatgpt_examples.json').read_text())
def e(x):return html.escape(str(x),quote=True)
def hidden(k,v):return f'<input type="hidden" name="{e(k)}" value="{e(v)}">'
def post(fields,body):return '<form method="post">'+''.join(hidden(k,v) for k,v in fields.items())+body+'</form>'
def render(cid,case_text,action='',answer=''):
    c=dict(cases[cid],text=case_text);r=run(c);p=packet(c,r)
    state={'id':cid,'text':case_text}
    outcome=None;label='';notice=''
    if p and action in ('api','paste','example'):
        try:
            if action=='api':outcome,label=generate(p);label='Live OpenAI API · '+label
            elif action=='paste':outcome=validate(answer,p);label='Manually imported response · origin not verified by app'
            else:
                if p['packet_id'] not in examples:raise ValueError('No recorded example for this version of the case.')
                outcome=validate(json.dumps(examples[p['packet_id']]),p);label='Recorded ChatGPT example · not a live model call'
        except ValueError as exc:notice=str(exc)
    intake='<label>Fictional case<select name="id">'+''.join(f'<option value="{i}" '+('selected' if i==cid else '')+'>'+e(i+' · '+v['text'][:58])+'</option>' for i,v in cases.items())+'</select></label><button>Load case</button>'
    change='<label>Full complaint<textarea name="text" rows="4" maxlength="2500">'+e(case_text)+'</textarea></label><button>Update case</button>'
    refs=''.join('<li><b>'+e(i)+'</b> · '+e(k)+': '+e(v)+'</li>' for i,k,v in r['sources'])
    controls=''
    if p:
        if p['packet_id'] in examples:controls+=post(dict(state,action='example'),'<button>View recorded ChatGPT example</button>')
        controls+=post(dict(state,action='api'),'<button>Generate with OpenAI API</button><small>Sends this fictional complaint, matched evidence and playbook to OpenAI.</small>')
        controls+='<details><summary>Use my ChatGPT account instead (no API key)</summary><p>Copy this prompt into a new ChatGPT chat, then paste its JSON response below.</p><textarea readonly rows="6" aria-label="Prompt for ChatGPT">'+e(prompt(p))+'</textarea>'+post(dict(state,action='paste'),'<textarea name="answer" required rows="4" aria-label="ChatGPT response" placeholder="Paste model JSON"></textarea><button>Import response</button>')+'</details>'
    else:controls='<p>Withheld before model access: priority or mismatched record ownership. Refer to a supervisor.</p>'
    result='<p>No model output for this view.</p>' if p else ''
    if outcome:
        result='<p class="status">'+e(label)+'</p><p><b>'+e(outcome['decision'].capitalize())+'</b> · '+e(outcome['rationale'])+'</p><p>Reviewer sources: '+e(', '.join(outcome['cites']))+'</p>'
        result+=('<label>Reviewer-editable customer acknowledgment<textarea rows="5">'+e(outcome['reply'])+'</textarea></label><small>Copy any edits before changing the case.</small>' if outcome['reply'] else '<p><b>Draft withheld. Human review required.</b></p>')
    template=(r['reply_draft'] if p and r['reply_draft'] else 'Withheld for human review.')
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Relay Case Desk</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#edf3f1;color:#1b3231;font:16px/1.5 system-ui,sans-serif}}header{{background:#103f3b;color:white;padding:20px max(5vw,20px)}}header h1{{margin:0}}main{{margin:auto;max-width:1200px;padding:20px}}.grid{{display:grid;grid-template-columns:1fr 1.2fr;gap:16px}}section{{background:white;padding:22px;border:1px solid #cbdbd5;border-radius:7px}}h2{{margin-top:0}}h3{{margin-bottom:4px}}button{{background:#14594f;color:white;padding:9px 14px;border:0;border-radius:4px;cursor:pointer}}textarea,select{{width:100%;padding:8px;margin:4px 0 8px;font:inherit}}form,details{{margin:10px 0}}small{{display:block;color:#45605b}}.status{{font-weight:650;color:#086452}}.alert{{color:#974128}}summary{{cursor:pointer}}@media(max-width:750px){{.grid{{grid-template-columns:1fr}}}}</style>
<header>MIT Sloan · 15.071 · Project 2<h1>Relay Case Desk</h1></header><main><p>Fictional training cases only. Compare a fixed acknowledgment with a model draft. A reviewer checks every output; nothing is sent to a customer.</p><div class="grid"><section><h2>Case and evidence</h2>{post({},intake)}{post({'id':cid},change)}<h3>Suggested investigation</h3>{e(r['title'])}<ul>{refs}</ul></section><section><h2>Reviewer comparison</h2><h3>1 · Template baseline</h3><p>{e(template)}</p><hr><h3>2 · Language model</h3>{controls}<p role="alert" class="alert">{e(notice)}</p>{result}</section></div></main></html>"""
class H(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def page(self,**kw):
        try:s=render(**kw).encode()
        except ValueError:return self.send_error(400,'Invalid fictional input.')
        self.send_response(200);self.send_header('Content-Type','text/html; charset=utf-8');self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(s)));self.end_headers();self.wfile.write(s)
    def do_GET(self):self.page(cid='F01',case_text=cases['F01']['text'])
    def do_POST(self):
        if self.headers.get('Origin') not in (None,'http://127.0.0.1:8765','http://localhost:8765'):return self.send_error(403)
        try:n=int(self.headers.get('Content-Length',0))
        except ValueError:return self.send_error(400)
        if not 0<n<=64000:return self.send_error(413)
        try:data={k:v[0] for k,v in parse_qs(self.rfile.read(n).decode(),keep_blank_values=True).items()}
        except UnicodeError:return self.send_error(400)
        cid=data.get('id','')
        if cid not in cases:return self.send_error(400)
        self.page(cid=cid,case_text=data.get('text',cases[cid]['text']),action=data.get('action',''),answer=data.get('answer',''))
if __name__=='__main__':
    print('Open http://127.0.0.1:8765',flush=True);ThreadingHTTPServer(('127.0.0.1',8765),H).serve_forever()
