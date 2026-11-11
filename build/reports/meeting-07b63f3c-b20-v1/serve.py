"""Serve only this local audition and its two PCM files, with byte-range seeking."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from datetime import datetime, timezone
import hashlib
import json
import math
import re

ROOT = Path(__file__).resolve().parent
PORT = 57157
FILES = {
    '/': (ROOT / 'listen/index.html', 'text/html; charset=utf-8'),
    '/recording.json': (ROOT / 'listen/recording.json', 'application/json'),
    '/declick.html': (ROOT / 'listen/declick.html', 'text/html; charset=utf-8'),
    '/audio/original.wav': (ROOT / 'data/audio/original.wav', 'audio/wav'),
    '/audio/b20-processed.wav': (ROOT / 'data/audio/b20-processed.wav', 'audio/wav'),
    '/audio/declick-3ms.wav': (ROOT / 'data/audio/declick-3ms.wav', 'audio/wav'),
}


class Handler(BaseHTTPRequestHandler):
    def send_file(self, body):
        entry = FILES.get(urlsplit(self.path).path)
        if entry is None:
            self.send_error(404); return
        path, mime = entry
        try:
            f = path.open('rb')
        except FileNotFoundError:
            self.send_error(503, 'Recording unavailable; mount Inbox'); return
        with f:
            size = f.seek(0, 2)
            start, end = 0, size - 1
            requested = self.headers.get('Range')
            if requested:
                match = re.fullmatch(r'bytes=(\d+)-(\d*)', requested)
                if not match:
                    self.send_error(416); return
                start = int(match[1])
                if match[2]:
                    end = min(int(match[2]), end)
                if not 0 <= start <= end < size:
                    self.send_error(416); return
            self.send_response(206 if requested else 200)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(end - start + 1))
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Cache-Control', 'no-store')
            if requested:
                self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            self.end_headers()
            if not body:
                return
            f.seek(start)
            remaining = end - start + 1
            try:
                while remaining:
                    chunk = f.read(min(262144, remaining))
                    if not chunk: break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def do_GET(self):
        self.send_file(True)

    def do_HEAD(self):
        self.send_file(False)

    def do_POST(self):
        if self.path != '/declick-feedback':
            self.send_error(404); return
        if self.headers.get('Origin') != f'http://127.0.0.1:{PORT}':
            self.send_error(403); return
        try:
            length = int(self.headers.get('Content-Length', 0))
            if not 0 < length <= 16000: raise ValueError()
            row = json.loads(self.rfile.read(length))
            if not isinstance(row, dict): raise ValueError()
            if row.get('artifacts') not in ('better', 'same', 'worse', 'uncertain'): raise ValueError()
            if row.get('normal_content') not in ('no', 'yes', 'uncertain'): raise ValueError()
            if not isinstance(row.get('notes', ''), str) or len(row.get('notes', '')) > 2000: raise ValueError()
            pos = row.get('position_sec')
            if type(pos) not in (int, float) or not math.isfinite(pos) or not 0 <= pos <= 115.86: raise ValueError()
            audit = json.loads((ROOT / 'audit.json').read_text())
            if row.get('reviewed_audio') != audit['candidate']['sha256']: raise ValueError()
        except (ValueError, TypeError):
            self.send_error(400); return
        saved = {'schema': 'hearlo-b20-declick-feedback-v1',
                 'recorded_at': datetime.now(timezone.utc).isoformat(),
                 'source_zip_sha256': audit['source_zip_sha256'],
                 'candidate_audio_sha256': audit['candidate']['sha256'],
                 **{key: row.get(key, '') for key in ('artifacts', 'normal_content', 'notes', 'position_sec')},
                 'training_gate': False, 'independent_blind_evaluation': False}
        data = (json.dumps(saved, ensure_ascii=False, indent=2) + '\n').encode()
        folder = ROOT / 'feedback'
        folder.mkdir(exist_ok=True)
        (folder / (hashlib.sha256(data).hexdigest() + '.json')).write_bytes(data)
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(b'{"saved":true}')


if __name__ == '__main__':
    ThreadingHTTPServer(('127.0.0.1', PORT), Handler).serve_forever()
