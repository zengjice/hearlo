from pathlib import Path
import hashlib
import importlib.util
import json
import tempfile
import threading
import urllib.error
import urllib.request
import soundfile as sf

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('onset_feedback_test',HERE/'serve.py');server=importlib.util.module_from_spec(spec);spec.loader.exec_module(server)
manifest=json.loads((HERE/'listening.json').read_text())
for clip in manifest['clips']:
    for name,digest in clip['audio_sha256'].items():
        file=HERE/f"data/clips/{clip['id']}-{name}.wav"
        assert hashlib.sha256(file.read_bytes()).hexdigest()==digest
        info=sf.info(file);assert info.samplerate==48000 and info.channels==2 and abs(info.duration-clip['duration_sec'])<1e-9
with tempfile.TemporaryDirectory(prefix='hearlo-onset-feedback-test-') as folder:
    server.FEEDBACK_DIR=Path(folder)/'feedback';http=server.ThreadingHTTPServer(('127.0.0.1',0),server.Handler)
    thread=threading.Thread(target=http.serve_forever,daemon=True);thread.start();origin=f'http://127.0.0.1:{http.server_port}'
    def post(body,source=origin):
        req=urllib.request.Request(origin+'/feedback',data=json.dumps(body).encode(),headers={'Content-Type':'application/json','Origin':source})
        try:
            with urllib.request.urlopen(req) as r:return r.status
        except urllib.error.HTTPError as e:return e.code
    try:
        with urllib.request.urlopen(urllib.request.Request(origin+'/clips/1-original.wav',headers={'Range':'bytes=0-15'})) as r:
            assert r.status==206 and len(r.read())==16 and r.headers['Content-Range'].startswith('bytes 0-15/')
        example={'package_sha256':server.package,'updates':[{'id':'1','listened':True,'filler':'uncertain','normal_content':'uncertain','notes':'SYNTHETIC TEST ONLY'}]}
        assert post(example,'http://untrusted.invalid')==403
        assert post({**example,'package_sha256':'wrong'})==400
        assert post({**example,'updates':[{'id':'1','listened':False,'filler':'less','normal_content':'no'}]})==400
        assert post(example)==200
        paths=list(server.FEEDBACK_DIR.glob('*.json'));assert len(paths)==1
        raw=paths[0].read_bytes();assert paths[0].stem==hashlib.sha256(raw).hexdigest()
        saved=json.loads(raw);assert saved['updates']==example['updates'] and saved['original_boundary_gate_failed'] is True and not saved['quality_accepted']
    finally:http.shutdown();http.server_close();thread.join()
result={'passed':True,'audio_hashes_and_duration':True,'http_range':True,'origin_and_package_validation':True,
        'partial_feedback_saved_in_isolated_temporary_directory_only':True,'formal_feedback_fabricated':False}
(HERE/'listening-verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
