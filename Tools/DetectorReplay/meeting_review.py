"""Review one continuous recording without turning unchecked audio into negatives."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit

from portable_review_server import make_server

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SCHEMA = 'hearlo-continuous-annotation-feedback-v1'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def validate(payload, package):
    if (payload.get('schema') != SCHEMA or payload.get('package_sha256') != package['package_sha256']
            or payload.get('training_gate') is not False):
        raise ValueError('标注版本不匹配，或错误地启用了训练。')
    known = {row['id']: row for row in package['segments']}
    updates = payload.get('updates')
    if not isinstance(updates, list) or not 1 <= len(updates) <= len(known):
        raise ValueError('没有需要保存的段落。')
    seen = set()
    for row in updates:
        if not isinstance(row, dict) or row.get('id') not in known or row['id'] in seen:
            raise ValueError('段落未知或重复。')
        seen.add(row['id'])
        segment = known[row['id']]
        if row.get('coverage') not in ('unreviewed', 'partial', 'complete'):
            raise ValueError('请选择本段检查范围。')
        if row['coverage'] != 'unreviewed' and row.get('listened') is not True:
            raise ValueError('确认标签前需听音。')
        if not isinstance(row.get('note', ''), str) or len(row.get('note', '')) > 2000:
            raise ValueError('备注过长。')
        annotations = row.get('annotations')
        if not isinstance(annotations, list) or len(annotations) > 150:
            raise ValueError('范围数量不正确。')
        ids, previous = set(), segment['start']
        for item in sorted(annotations, key=lambda x: x.get('start', -1)):
            if not isinstance(item.get('id'), str) or not 1 <= len(item['id']) <= 100 or item['id'] in ids:
                raise ValueError('范围编号未知或重复。')
            ids.add(item['id'])
            a, b = item.get('start'), item.get('end')
            if type(a) is not int or type(b) is not int or not previous <= a < b <= segment['end']:
                raise ValueError('范围必须在当前段内，且不能重叠。')
            previous = b
            if item.get('label') not in ('weaken', 'keep', 'unknown'):
                raise ValueError('标签只能是弱化、保留或不确定。')
            if not isinstance(item.get('note', ''), str) or len(item.get('note', '')) > 1000:
                raise ValueError('范围备注过长。')


def saved_state(directory, package):
    state = {}
    paths = sorted(directory.glob('meeting-*.json'), key=lambda p: (p.stat().st_mtime_ns, p.name))
    for path in paths:
        raw = path.read_bytes()
        if path.stem != 'meeting-' + digest(raw):
            raise ValueError('已保存反馈摘要不符。')
        payload = json.loads(raw)
        validate(payload, package)
        for row in payload['updates']:
            state[row['id']] = {**row, 'feedback_file': path.name, 'saved_at': payload.get('recorded_at')}
    return state


def supervision(package, state):
    """Source-sample labels only. No feature extraction, fitting or quality claim."""
    ranges = []
    guard = package['edge_uncertainty_samples']
    covered_end = 0
    for segment in package['segments']:
        row = state.get(segment['id'], {})
        coverage = row.get('coverage', 'unreviewed')
        annotations = row.get('annotations', []) if coverage != 'unreviewed' else []
        a, b = segment['start'], segment['end']
        if a < covered_end or b > package['source_frames'] or b <= a:
            raise ValueError('Review segments must be ordered and non-overlapping.')
        if a > covered_end:
            ranges.append({'start': covered_end, 'end': a, 'label': 'unknown'})
        covered_end = b
        edges = {a, b}
        for item in annotations:
            edges.update(max(a, min(b, p)) for p in (
                item['start'] - guard, item['start'], item['start'] + guard,
                item['end'] - guard, item['end'], item['end'] + guard))
        ordered = sorted(edges)
        for lo, hi in zip(ordered, ordered[1:]):
            middle = (lo + hi) / 2
            label = 'keep' if coverage == 'complete' else 'unknown'
            for item in annotations:
                if item['start'] <= middle < item['end']:
                    label = item['label']
            if any(abs(middle - item[edge]) < guard for item in annotations for edge in ('start', 'end')):
                label = 'unknown'
            if ranges and ranges[-1]['label'] == label and ranges[-1]['end'] == lo:
                ranges[-1]['end'] = hi
            else:
                ranges.append({'start': lo, 'end': hi, 'label': label})
    if covered_end < package['source_frames']:
        ranges.append({'start': covered_end, 'end': package['source_frames'], 'label': 'unknown'})
    return {'schema': 'hearlo-source-supervision-v1', 'package_sha256': package['package_sha256'],
            'source_id': package['source_id'], 'source_rate': package['source_rate'],
            'source_frames': package['source_frames'], 'role': package['role'],
            'all_segments_checked': all(state.get(s['id'], {}).get('coverage') == 'complete' for s in package['segments']),
            'known_seconds': {label: sum(r['end'] - r['start'] for r in ranges if r['label'] == label) / package['source_rate']
                              for label in ('weaken', 'keep', 'unknown')},
            'ranges': ranges, 'training_gate': False, 'training_started': False}


def create_server(package_path, directory, port):
    package = json.loads(package_path.read_text())
    expected = package.pop('package_sha256')
    if digest(json.dumps(package, sort_keys=True, ensure_ascii=False).encode()) != expected:
        raise ValueError('标注包摘要不符。')
    package['package_sha256'] = expected
    audio = (package_path.parent / package['audio_file']).read_bytes()
    if digest(audio) != package['audio_sha256']:
        raise ValueError('原声音频摘要不符。')
    for field in ('original_source', 'primary_feedback'):
        if digest((ROOT / package[field + '_path']).read_bytes()) != package[field + '_sha256']:
            raise ValueError('原声或已确认内容来源发生变化。')
    saved_state(directory, package)
    page = {'html': (HERE / 'meeting_review.html').read_bytes(), 'package': package, 'validate': validate,
            'assets': {'/recording.wav': (audio, 'audio/wav'),
                       '/meeting_review.js': ((HERE / 'meeting_review.js').read_bytes(), 'text/javascript; charset=utf-8'),
                       '/meeting_review_state.js': ((HERE / 'meeting_review_state.js').read_bytes(), 'text/javascript; charset=utf-8')}}
    server = make_server(ROOT, directory, port, pages={'meeting': page})
    handler = server.RequestHandlerClass
    original_get = handler.do_GET

    def do_get(self):
        path = urlsplit(self.path).path
        if path not in ('/api/meeting-state', '/api/meeting-supervision'):
            return original_get(self)
        if not self.valid_host():
            return self.respond(403, {'error': '只接受本机地址。'})
        try:
            state = saved_state(directory, package)
            return self.respond(200, {'package': package, 'saved': state} if path.endswith('state') else supervision(package, state))
        except (ValueError, KeyError, OSError) as error:
            return self.respond(500, {'error': str(error)})
    handler.do_GET = do_get
    return server


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--package', type=Path, default=ROOT / 'build/review/meeting-training-annotation-v1/package.json')
    parser.add_argument('--feedback-dir', type=Path)
    parser.add_argument('--port', type=int, default=57154)
    args = parser.parse_args()
    destination = args.feedback_dir or args.package.parent / 'feedback'
    server = create_server(args.package, destination, args.port)
    print(f'http://127.0.0.1:{server.server_port}/meeting.html', flush=True)
    server.serve_forever()
