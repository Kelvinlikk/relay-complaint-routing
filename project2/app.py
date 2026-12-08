"""Local demo: only the case text is user-supplied. Record lookup uses bundled fixtures."""
import html, json, os
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs
from agent import ROOT, run
cases={c['id']:c for c in json.loads((ROOT/'fixtures.json').read_text())}
e=lambda x:html.escape(str(x),quote=True)
class H(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_GET(self): self.page('F01',None,None)
    def do_POST(self):
        if self.headers.get('Origin') not in (None,'http://127.0.0.1:8765','http://localhost:8765'):return self.send_error(403)
        size=int(self.headers.get('Content-Length','0'))
        if not 0<size<=12000:return self.send_error(413)
        d=parse_qs(self.rfile.read(size).decode());cid=d.get('id',['F01'])[0]
        if cid not in cases:return self.send_error(400)
        self.page(cid,d.get('text',[''])[0] if 'newtext' in d else None, d.get('disposition',[None])[0])
    def page(self,cid,custom,disp):
        c=dict(cases[cid]); c['text']=c['text'] if custom is None else custom
        try: r=run(c, model=os.getenv('RELAY_MODEL'))
        except ValueError:return self.send_error(400,'Use a nonempty fictional narrative of up to 2,500 characters.')
        def opts():
            return ''.join(f'<option value="{i}" '+('selected' if i==cid else '')+'>'+e(i+' · '+v['text'][:55])+'</option>' for i,v in cases.items())
        refs=''.join('<li><b>'+e(s[0])+'</b> &nbsp;'+e(s[1])+': '+e(s[2])+'</li>' for s in r['sources'])
        qs=r['analyst_question']
        question='' if qs is None else '<p><b>Unverified analyst question:</b> '+e(qs['text'])+' '+e(qs['cites'])+'</p>'
        reply=('<label>Edit draft locally<textarea aria-label="Acknowledgment draft" rows="4">'+e(r['reply_draft'])+'</textarea></label><small>Copy your edit before changing cases. Edits are not saved or sent.</small>' if r['reply_draft'] else '<p>Withheld. Supervisor review is required.</p>')
        body=f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>Relay Case Desk</title><style>
        *{{box-sizing:border-box}}body{{margin:0;background:#f0f4f1;color:#152a2b;font:16px/1.5 system-ui,sans-serif}}header{{background:#103f3b;color:white;padding:22px 6vw}}header small{{color:#bbe5d8}}main{{margin:28px auto;max-width:1120px;padding:0 24px}}h1{{margin:0;font-size:34px}}h2{{margin:2px 0 8px}}h3{{margin:16px 0 4px}}.cols{{display:grid;grid-template-columns:minmax(300px,0.85fr) minmax(350px,1.3fr);gap:18px}}section{{background:white;border:1px solid #cbd8d4;padding:22px}}select,textarea{{width:100%;padding:10px;margin:5px 0 12px}}button{{background:#14594f;color:white;border:0;padding:9px 14px;border-radius:4px}}li{{margin:.5em 0}}small{{color:#506763}}.tag{{color:#8a4918;font-weight:bold}}.out{{white-space:pre-wrap}} @media(max-width:760px){{.cols{{grid-template-columns:1fr}}}}
        </style><header><small>15.071 &nbsp;/&nbsp; FINANCIAL COMPLAINT OPERATIONS</small><h1>Relay Case Desk</h1></header><main><div class="cols"><section><h2>Case intake</h2><small>Synthetic records only. Select another case to replace its linked evidence.</small>
        <form method=post><label>Example<select name=id>{opts()}</select></label><button>Load case and run</button></form><hr>
        <form method=post><input type=hidden name=id value="{cid}"><input type=hidden name=newtext value=1><label>Complaint narrative<textarea name=text rows=4 maxlength=2500>{e(c['text'])}</textarea></label><button>Run with current records</button></form>
        <h3>Execution trace</h3><ol>{''.join('<li>'+e(i)+'</li>' for i in r['trace'])}</ol></section>
        <section><small>{e(cid)} &nbsp; / &nbsp; {e(r['desk'])}</small><h2>{e(r['title'])}</h2><span class=tag>Reviewer decision required</span>
        <p>{e(r["summary"])}</p><small>Urgency: {e(r["priority_signal"])}</small><h3>Evidence and policy</h3><ul>{refs}</ul>{question}<details><summary>View generated handoff</summary><p class=out>{e(r['note'])}</p></details><h3>Customer acknowledgment draft</h3>{reply}<h3>Reviewer disposition</h3>
        <form method=post><input type=hidden name=id value="{cid}"><input type=hidden name=newtext value=1><input type=hidden name=text value="{e(c['text'])}"><select name=disposition><option>Accept draft</option><option>Request more evidence</option><option>Escalate to supervisor</option></select><button>Preview disposition</button></form>
        <p>{('Local preview: '+e(disp)+'. ') if disp in ('Accept draft','Request more evidence','Escalate to supervisor') else ''}<small>No account action, message or persistent case update.</small></p></section></div></main></html>'''
        b=body.encode();self.send_response(200);self.send_header('Content-Type','text/html; charset=utf-8');self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
if __name__=='__main__':
    print('Open http://127.0.0.1:8765');HTTPServer(('127.0.0.1',8765),H).serve_forever()
