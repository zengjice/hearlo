from pathlib import Path
from datetime import datetime,timezone
from http.server import ThreadingHTTPServer
import hashlib
import importlib.util
import json
import math

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PORT=57165
FEEDBACK_DIR=HERE/'full-feedback'
spec=importlib.util.spec_from_file_location('full_audition_range',ROOT/'build/reports/meeting-07b63f3c-b20-v1/serve.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
manifest=json.loads((HERE/'full-listening.json').read_text())
package=hashlib.sha256((HERE/'full-listening.json').read_bytes()).hexdigest()
base.FILES={'/':(HERE/'full.html','text/html; charset=utf-8'),'/manifest.json':(HERE/'full-listening.json','application/json')}
for name,row in manifest['audio'].items():base.FILES['/audio/'+name+'.wav']=(ROOT/row['path'],'audio/wav')

class Handler(base.Handler):
    def do_POST(self):
        if self.path!='/feedback':self.send_error(404);return
        if self.headers.get('Origin')!=f'http://127.0.0.1:{self.server.server_port}':self.send_error(403);return
        try:
            size=int(self.headers.get('Content-Length',0));assert 0<size<=16000
            row=json.loads(self.rfile.read(size));assert isinstance(row,dict) and row.get('package_sha256')==package
            assert row.get('filler') in ('less','same','more','uncertain') and row.get('normal_content') in ('no','yes','uncertain')
            assert row.get('transition','') in ('natural','abrupt','uncertain') and row.get('listened') is True
            assert isinstance(row.get('notes',''),str) and len(row.get('notes',''))<=2000
            pos=row.get('position_sec');assert type(pos) in (int,float) and math.isfinite(pos) and 0<=pos<=manifest['duration_sec']
        except (ValueError,TypeError,AssertionError):self.send_error(400);return
        saved={'schema':'hearlo-guarded-continuity-feedback-v1','recorded_at':datetime.now(timezone.utc).isoformat(),'package_sha256':package,
            'experiment':'qwen-guarded-continuity-v1','native_trace_sha256':manifest['native_trace_sha256'],'model_sha256':manifest['model_sha256'],'audio_sha256':{k:v['sha256'] for k,v in manifest['audio'].items()},
            'source_zip_sha256':manifest['source_zip_sha256'],**{k:row.get(k,'') for k in ('filler','normal_content','transition','notes','listened','position_sec')},
            'independent_blind_evaluation':False,'whole_recording_listened_assumed':False,'quality_accepted':False,'original_boundary_gate_failed':True,'single_head_dev_gate_passed':False,'unseen_phase_boundary_gate_passed':False,'deployed_action_heads':2,'model_hash_artifact':'two-head ONNX'}
        raw=(json.dumps(saved,ensure_ascii=False,indent=2)+'\n').encode();FEEDBACK_DIR.mkdir(exist_ok=True)
        with (FEEDBACK_DIR/(hashlib.sha256(raw).hexdigest()+'.json')).open('xb') as f:f.write(raw)
        self.send_response(200);self.send_header('Content-Type','application/json');self.end_headers();self.wfile.write(b'{"saved":true}')

if __name__=='__main__':
    print(f'http://127.0.0.1:{PORT}/',flush=True);ThreadingHTTPServer(('127.0.0.1',PORT),Handler).serve_forever()
