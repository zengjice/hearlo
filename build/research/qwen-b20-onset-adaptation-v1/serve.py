from pathlib import Path
from datetime import datetime,timezone
from http.server import ThreadingHTTPServer
import hashlib
import importlib.util
import json

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PORT=57161
FEEDBACK_DIR=HERE/'feedback'
spec=importlib.util.spec_from_file_location('onset_range_server',ROOT/'build/reports/meeting-07b63f3c-b20-v1/serve.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
manifest=json.loads((HERE/'listening.json').read_text())
package=hashlib.sha256((HERE/'listening.json').read_bytes()).hexdigest()
base.FILES={'/':(HERE/'listen.html','text/html; charset=utf-8'),'/manifest.json':(HERE/'listening.json','application/json'),
    '/full/original.wav':(ROOT/'build/reports/meeting-07b63f3c-b20-v1/data/audio/original.wav','audio/wav'),
    '/full/baseline.wav':(HERE.parent/'b20-frame-diagnosis-v1/data/candidate.wav','audio/wav'),
    '/full/candidate.wav':(HERE/'data/candidate.wav','audio/wav')}
for clip in manifest['clips']:
    for variant in ('original','baseline','candidate'):
        name=f"{clip['id']}-{variant}.wav";base.FILES['/clips/'+name]=(HERE/'data/clips'/name,'audio/wav')

class Handler(base.Handler):
    def do_POST(self):
        if self.path!='/feedback':self.send_error(404);return
        if self.headers.get('Origin')!=f'http://127.0.0.1:{self.server.server_port}':self.send_error(403);return
        try:
            size=int(self.headers.get('Content-Length',0));assert 0<size<=16000
            payload=json.loads(self.rfile.read(size));assert payload.get('package_sha256')==package
            rows=payload.get('updates');assert isinstance(rows,list) and 1<=len(rows)<=2
            ids=set()
            for row in rows:
                assert isinstance(row,dict) and row.get('id') in ('1','2') and row['id'] not in ids;ids.add(row['id'])
                assert row.get('listened') is True and row.get('filler') in ('less','same','more','uncertain')
                assert row.get('normal_content') in ('no','yes','uncertain')
                assert isinstance(row.get('notes',''),str) and len(row.get('notes',''))<=2000
        except (ValueError,TypeError,AttributeError,AssertionError):self.send_error(400);return
        saved={'schema':'hearlo-onset-boundary-feedback-v1','package_sha256':package,'recorded_at':datetime.now(timezone.utc).isoformat(),
            'source_zip_sha256':manifest['source_zip_sha256'],'model_sha256':manifest['model_sha256'],
            'updates':[{k:row.get(k,'') for k in ('id','listened','filler','normal_content','notes')} for row in rows],
            'independent_blind_evaluation':False,'quality_accepted':False,'original_boundary_gate_failed':True}
        raw=(json.dumps(saved,ensure_ascii=False,indent=2)+'\n').encode();FEEDBACK_DIR.mkdir(exist_ok=True)
        with (FEEDBACK_DIR/(hashlib.sha256(raw).hexdigest()+'.json')).open('xb') as f:f.write(raw)
        self.send_response(200);self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(b'{"saved":true}')

if __name__=='__main__':
    print(f'http://127.0.0.1:{PORT}/',flush=True);ThreadingHTTPServer(('127.0.0.1',PORT),Handler).serve_forever()
