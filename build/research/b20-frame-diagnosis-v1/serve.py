"""Use the existing ranged audio server; save this experiment's feedback separately."""
from pathlib import Path
from datetime import datetime, timezone
from http.server import ThreadingHTTPServer
import hashlib
import importlib.util
import json
import math

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = ROOT/'build/reports/meeting-07b63f3c-b20-v1'
spec = importlib.util.spec_from_file_location('ranged_server', OLD/'serve.py')
base = importlib.util.module_from_spec(spec); spec.loader.exec_module(base)
PORT = 57160
base.FILES = {'/': (HERE/'listen.html', 'text/html; charset=utf-8'),
              '/recording.json': (HERE/'recording.json', 'application/json'),
              '/audio/original.wav': (OLD/'data/audio/original.wav', 'audio/wav'),
              '/audio/baseline.wav': (HERE/'data/baseline.wav', 'audio/wav'),
              '/audio/candidate.wav': (HERE/'data/candidate.wav', 'audio/wav')}


class Handler(base.Handler):
    def do_POST(self):
        if self.path != '/declick-feedback':
            self.send_error(404); return
        if self.headers.get('Origin') != f'http://127.0.0.1:{PORT}':
            self.send_error(403); return
        try:
            size = int(self.headers.get('Content-Length', 0))
            if not 0 < size <= 16000:
                raise ValueError('Invalid size')
            row = json.loads(self.rfile.read(size))
            if not isinstance(row, dict) or row.get('artifacts') not in ('better', 'same', 'worse', 'uncertain'):
                raise ValueError('Missing comparison')
            if row.get('normal_content') not in ('no', 'yes', 'uncertain'):
                raise ValueError('Missing normal-content answer')
            if not isinstance(row.get('notes', ''), str) or len(row.get('notes', '')) > 2000:
                raise ValueError('Invalid notes')
            pos = row.get('position_sec')
            if type(pos) not in (int, float) or not math.isfinite(pos) or not 0 <= pos <= 115.86:
                raise ValueError('Invalid position')
            manifest = json.loads((HERE/'listening.json').read_text())
            if row.get('reviewed_audio') != manifest['audio_sha256']['candidate']:
                raise ValueError('Wrong audio')
        except (ValueError, TypeError):
            self.send_error(400); return
        saved = {'schema': 'hearlo-b20-continuation-feedback-v1', 'recorded_at': datetime.now(timezone.utc).isoformat(),
                 'source_zip_sha256': manifest['source_zip_sha256'], 'audio_sha256': manifest['audio_sha256'],
                 **{k: row.get(k, '') for k in ('artifacts', 'normal_content', 'notes', 'position_sec')},
                 'training_gate': False, 'independent_blind_evaluation': False}
        raw = (json.dumps(saved, ensure_ascii=False, indent=2)+'\n').encode()
        folder = HERE/'feedback'; folder.mkdir(exist_ok=True)
        with (folder/(hashlib.sha256(raw).hexdigest()+'.json')).open('xb') as f:
            f.write(raw)
        self.send_response(200); self.send_header('Content-Type', 'application/json'); self.end_headers()
        self.wfile.write(b'{"saved":true}')


if __name__ == '__main__':
    print(f'http://127.0.0.1:{PORT}/', flush=True)
    ThreadingHTTPServer(('127.0.0.1', PORT), Handler).serve_forever()
