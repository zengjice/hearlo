import argparse
import hashlib
import importlib.util
import json
from datetime import datetime, timezone
from http.server import ThreadingHTTPServer
from pathlib import Path

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('audio_ranges',HERE.parents[1]/'reports/meeting-07b63f3c-b20-v1/serve.py')
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
folder=HERE/'listen'
manifest=folder/'manifest.json'
base.FILES={'/':(folder/'index.html','text/html; charset=utf-8'),'/manifest.json':(manifest,'application/json')}
for key in json.loads(manifest.read_text())['audio']:
    base.FILES['/'+key+'.wav']=(folder/(key+'.wav'),'audio/wav')
package=hashlib.sha256(manifest.read_bytes()).hexdigest()

class Handler(base.Handler):
    def do_POST(self):
        if self.path!='/feedback':
            self.send_error(404)
            return
        if self.headers.get('Origin')!=f'http://127.0.0.1:{self.server.server_port}':
            self.send_error(403)
            return
        try:
            size=int(self.headers.get('Content-Length',0))
            if not 0<size<=12000:
                raise ValueError()
            row=json.loads(self.rfile.read(size))
            if set(row)!={'package','timbre','wrong_person','notes'} or row['package']!=package:
                raise ValueError()
            if any(row[key] not in ('yes','no','uncertain') for key in ('timbre','wrong_person')):
                raise ValueError()
            if not isinstance(row['notes'],str) or len(row['notes'])>2000:
                raise ValueError()
        except (ValueError,TypeError,KeyError):
            self.send_error(400)
            return
        row['recorded_at']=datetime.now(timezone.utc).isoformat()
        data=(json.dumps(row,ensure_ascii=False,indent=2)+'\n').encode()
        receipt=hashlib.sha256(data).hexdigest()
        dest=self.server.feedback_dir
        dest.mkdir(exist_ok=True,parents=True)
        with (dest/(receipt+'.json')).open('xb') as output:
            output.write(data)
        body=json.dumps({'saved':True,'receipt':receipt}).encode()
        self.send_response(201)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(body)))
        self.end_headers()
        self.wfile.write(body)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=57168)
    parser.add_argument('--feedback-dir',type=Path,default=HERE/'feedback')
    args=parser.parse_args()
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    server.feedback_dir=args.feedback_dir
    server.serve_forever()
