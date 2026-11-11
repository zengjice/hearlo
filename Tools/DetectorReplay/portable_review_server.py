"""Serve listening packages with direct, local feedback saving."""
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(__file__).with_name('portable_review.js')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def load_pages(root):
    normal_dir = root / 'build/review/aishell1-normal-v1'
    smooth_dir = root / 'build/review/strong-fade-ab-v1'
    pages = {}
    packages = [('normal', normal_dir, 'page-manifest.json'),
                ('smooth', smooth_dir, 'portable-package.json')]
    for kind, name in [('continuous', 'continuous-fade-ab-v1'), ('interval', 'interval-fade-v1'),
                       ('factors', 'envelope-factors-v1'), ('context', 'context-transition-v1')]:
        folder = root / 'build/review' / name
        if (folder / 'portable-package.json').exists():
            packages.append((kind, folder, 'portable-package.json'))
    for kind, folder, metadata in packages:
        manifest = json.loads((folder / metadata).read_text())
        source = (root / manifest['output']).read_bytes()
        if digest(source) != manifest['html_sha256']:
            raise ValueError('Original review page changed')
        validator = module(folder / 'import_feedback.py', f'{kind}_feedback')
        package = json.loads((folder / 'package.json').read_text()) if kind == 'normal' else manifest
        text = source.decode()
        # Preserve the published audio and package; replace only the download handler.
        if kind in ('normal', 'smooth'):
            start = text.index("$('form').addEventListener('submit'" if kind == 'normal'
                               else "$('feedback').addEventListener('submit'")
            end = text.index('</script>', start)
            text = text[:start] + text[end:]
        text = text.replace("connect-src 'none'", "connect-src 'self'")
        text = text.replace("script-src 'unsafe-inline'", "script-src 'self' 'unsafe-inline'")
        text = text.replace('没有录音或上传；只会保存你明确选择的条目。暂时答不完也可保存。',
                            '不录音、不向外网上传；点击保存后，反馈直接写入这台 Mac。暂时答不完也可保存。')
        text = text.replace('没有录音或上传。此页只比较过渡',
                            '不录音、不向外网上传；点击保存后，反馈直接写入这台 Mac。此页只比较过渡')
        text = text.replace('本页可复制到另一台 Mac 后直接打开。音频在文件内，', '音频已包含在本页中，')
        text = text.replace('音频已包含在此文件中，可复制到另一台 Mac 后直接用浏览器打开。', '音频已包含在本页中。')
        text = text.replace('保存已确认的反馈 JSON', '保存反馈到本机').replace('保存反馈 JSON', '保存反馈到本机')
        text = text.replace('听完并选择后，可将反馈保存到本机。', '听完并选择后，点击保存；看到“保存成功”才表示已收到。')
        if kind not in ('factors', 'context'):
            text = text.replace('</body>', '<script src="/portable_review.js"></script></body>')
        pages[kind] = dict(html=text.encode(), validate=validator.validate, package=package)
    return pages


def make_server(root, destination, port, pages=None):
    if pages is None:
        pages = load_pages(root)

    class Handler(BaseHTTPRequestHandler):
        def respond(self, status, body, mime='application/json; charset=utf-8'):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(body)

        def valid_host(self):
            return self.headers.get('Host') in {
                f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}

        def do_GET(self):
            if not self.valid_host():
                return self.respond(403, {'error': '只接受本机地址。'})
            path = urlsplit(self.path).path
            if path == '/portable_review.js':
                return self.respond(200, ASSETS.read_bytes(), 'text/javascript; charset=utf-8')
            for kind, page in pages.items():
                if path == f'/{kind}.html':
                    return self.respond(200, page['html'], 'text/html; charset=utf-8')
                if path in page.get('assets', {}):
                    body, mime = page['assets'][path]
                    return self.respond(200, body, mime)
            return self.respond(404, {'error': '未找到页面。'})

        def do_POST(self):
            if (not self.valid_host()
                    or self.headers.get('Origin') != 'http://' + self.headers.get('Host', '')
                    or self.headers.get('X-Hearlo-Review') != '1'):
                return self.respond(403, {'error': '请从本机复核页面保存。'})
            kind = next((k for k in pages if self.path == f'/api/feedback/{k}'), None)
            if kind is None:
                return self.respond(404, {'error': '未找到保存入口。'})
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 65536:
                    raise ValueError('反馈大小不正确。')
                payload = json.loads(self.rfile.read(size))
                pages[kind]['validate'](payload, pages[kind]['package'])
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                return self.respond(400, {'error': f'反馈校验失败：{exc}'})
            raw = (json.dumps(payload, ensure_ascii=False, indent=2) + '\n').encode()
            checksum = digest(raw)
            filename = f'{kind}-{checksum}.json'
            try:
                destination.mkdir(parents=True, exist_ok=True)
                path = destination / filename
                try:
                    with path.open('xb') as stream:
                        stream.write(raw)
                except FileExistsError:
                    if path.read_bytes() != raw:
                        raise OSError('Existing feedback differs')
                if path.read_bytes() != raw:
                    raise OSError('Saved feedback differs')
            except OSError:
                return self.respond(500, {'error': '未保存成功，请保留页面并重试；草稿仍保留。'})
            count = len(payload['updates']) if kind in ('normal', 'factors', 'context', 'qwen-risk') else 1
            return self.respond(201, dict(saved=True, file=filename, sha256=checksum, count=count))

    return ThreadingHTTPServer(('127.0.0.1', port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=57130)
    parser.add_argument('--feedback-dir', type=Path, default=ROOT / 'build/review/portable-feedback')
    args = parser.parse_args()
    server = make_server(ROOT, args.feedback_dir, args.port)
    print(f'Review pages: http://127.0.0.1:{server.server_port}/normal.html and /smooth.html', flush=True)
    server.serve_forever()


if __name__ == '__main__':
    main()
