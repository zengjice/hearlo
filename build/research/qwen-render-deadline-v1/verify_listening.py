from pathlib import Path
from http.server import ThreadingHTTPServer
import hashlib
import importlib.util
import json
import tempfile
import threading
import urllib.error
import urllib.request

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('isolated_listening_server',HERE/'serve_listening.py')
server=importlib.util.module_from_spec(spec);spec.loader.exec_module(server)

def main():
    checks=[]
    with tempfile.TemporaryDirectory(prefix='feedback-check-',dir=HERE/'data') as directory:
        server.FEEDBACK_DIR=Path(directory)
        http=ThreadingHTTPServer(('127.0.0.1',0),server.Handler)
        worker=threading.Thread(target=http.serve_forever,daemon=True);worker.start()
        origin=f'http://127.0.0.1:{http.server_port}'
        def request(path,data=None,headers=None):
            req=urllib.request.Request(origin+path,data=data,headers=headers or {})
            try:
                with urllib.request.urlopen(req) as response:return response.status,response.read(),dict(response.headers)
            except urllib.error.HTTPError as e:return e.code,e.read(),dict(e.headers)
        try:
            for key in ('original','baseline','candidate'):
                status,body,headers=request('/audio/'+key+'.wav',headers={'Range':'bytes=0-63'})
                assert status==206 and len(body)==64 and headers['Content-Range'].startswith('bytes 0-63/')
                checks.append(key+' range seeking')
            payload={'package_sha256':server.package,'filler':'uncertain','normal_content':'uncertain','transition':'uncertain',
                'notes':'AUTOMATED FIXTURE — not human feedback','listened':True,'position_sec':93.0}
            post=lambda row,where=origin:request('/feedback',json.dumps(row).encode(),{'Origin':where,'Content-Type':'application/json'})
            assert post(payload,'http://example.invalid')[0]==403
            assert post({**payload,'package_sha256':'invalid'})[0]==400
            assert post({**payload,'transition':''})[0]==400
            assert post({**payload,'listened':False})[0]==400
            assert not list(Path(directory).glob('*.json'))
            assert post(payload)[0]==200
            files=list(Path(directory).glob('*.json'));assert len(files)==1
            raw=files[0].read_bytes();saved=json.loads(raw)
            assert hashlib.sha256(raw).hexdigest()==files[0].stem
            assert saved['package_sha256']==server.package and saved['notes']==payload['notes']
            assert saved['native_trace_sha256']==server.manifest['native_trace_sha256'] and not saved['quality_accepted']
            checks.extend(['foreign origin rejected','wrong package rejected','unanswered transition rejected','unlistened rejected','bound feedback saved in isolated temporary directory'])
        finally:http.shutdown();http.server_close();worker.join()
    result={'passed':True,'checks':checks,'formal_human_feedback_written':False}
    (HERE/'listening-http-verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
