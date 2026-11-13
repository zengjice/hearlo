"""One fixed confirmation-rule change on existing scores, with KEEP regression gates."""
from pathlib import Path
import hashlib
import importlib.util
import json
import sys
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT/'Tools/DetectorReplay'))
from confirmed_continuation import ContinuationGate
from diagnose import probabilities


def read(path):
    return json.loads(path.read_text())


def masks(queries, scores, n, rate=16000, clock_shift=0, cursors=None):
    gate = ContinuationGate(0.005040474721221557)
    before, after = np.zeros(n, bool), np.zeros(n, bool)
    original, proposed = [], []
    for row, probability in zip(queries, scores):
        end, cell = map(int, row[:2])
        lo, hi = (cell-2)*320*rate//16000+clock_shift, cell*320*rate//16000+clock_shift
        captured = end*rate//16000+clock_shift+32*rate//16000
        played = max(0, captured-rate//10)
        if cursors is not None:
            if end not in cursors:
                continue
            played, captured = cursors[end]
        strict = probability.min() >= gate.threshold
        accepted = gate.accept(cell, probability)
        lo, hi = max(0, lo), min(n, hi)
        if hi <= lo or hi <= played:
            continue
        command = {'source_start': lo, 'source_end': hi, 'played_cursor': played, 'captured_cursor': captured}
        if strict:
            before[max(lo, played):hi] = True
            original.append(command)
        if accepted:
            after[max(lo, played):hi] = True
            proposed.append(command)
    return before, after, original, proposed


def score(before, after, spans, targets, rate):
    assert np.all(after[before]), 'Continuation must retain every original accepted sample'
    keep = np.zeros(len(before), bool)
    for a, b, label in spans:
        if label == 0:
            keep[a:b] = True
    rows = [{'id': key, 'before_fraction': float(before[a:b].mean()), 'after_fraction': float(after[a:b].mean())}
            for key, a, b in targets]
    return {'additional_known_keep_samples': int((after & ~before & keep).sum()),
            'additional_known_keep_ms': int((after & ~before & keep).sum())*1000/rate,
            'new_ms': int((after & ~before).sum())*1000/rate,
            'before_half': sum(r['before_fraction'] >= .5 for r in rows),
            'after_half': sum(r['after_fraction'] >= .5 for r in rows), 'targets': rows}


def development():
    dataset = ROOT/'datasets/2026-11-10-v1'
    rows = []
    previous = {str(r['id']): r for r in read(ROOT/'build/research/qwen-single-head-anchored-v1/dev-evaluation.json')['rows']}
    for entry in read(dataset/'manifests/qwen-exposed-dev.json')['contexts']:
        key = str(entry['id'])
        qfile = ROOT/f'build/research/meeting-primary-adaptation-v1/native/dev-{key}/queries.csv'
        lfile = ROOT/f'build/research/qwen-single-head-anchored-v1/dev-logits/{key}.npz'
        assert hashlib.sha256(qfile.read_bytes()).hexdigest() == previous[key]['query_sha256']
        assert hashlib.sha256(lfile.read_bytes()).hexdigest() == previous[key]['logits_sha256']
        q = np.loadtxt(qfile, delimiter=',', ndmin=2)[:, [1, 5]]
        with np.load(lfile) as z:
            l = z['logits'].astype(float)
        p = np.exp(-np.logaddexp(0, -(l[..., 1]-l[..., 0])))
        with np.load(dataset/entry['input']['file']) as z:
            n = len(z['quantized_PCM'])
        before, after, _, _ = masks(q, p, n, clock_shift=-32)
        job = entry['source_context']
        targets = [(r['candidate_id'], *r['selected_samples']) for r in job.get('intervals', []) if r['default_action'] == 1]
        rows.append({'id': key, **score(before, after, job.get('source_safe_spans', []), targets, 16000)})
    return {'contexts': len(rows), 'additional_known_keep_ms': sum(r['additional_known_keep_ms'] for r in rows),
            'before_half': sum(r['before_half'] for r in rows), 'after_half': sum(r['after_half'] for r in rows),
            'rows': rows, 'arrival': 'Ideal zero-compute; regression rejection screen, not deployment latency.'}


def old_meeting():
    q = np.loadtxt(ROOT/'build/research/meeting-primary-adaptation-v1/native/meeting/queries.csv', delimiter=',', ndmin=2)[:, [1, 5]]
    with np.load(ROOT/'build/research/qwen-single-head-anchored-v1/train-logits/meeting.npz') as z:
        l = z['logits'].astype(float)
    p = np.exp(-np.logaddexp(0, -(l[..., 1]-l[..., 0])))
    manifest = read(ROOT/'datasets/2026-11-10-v1/manifests/meeting-ec32e540.json')
    n = max(r['end'] for r in manifest['source_supervision'])
    before, after, _, _ = masks(q, p, n, rate=48000, clock_shift=-96)
    spans = [(r['start'], r['end'], 0 if r['label'] == 'keep' else 1 if r['label'] == 'weaken' else -1)
             for r in manifest['source_supervision']]
    targets = [(a['id'], a['start'], a['end']) for row in read(ROOT/'build/research/meeting-primary-adaptation-v1/review-snapshot.json')['saved'].values()
               for a in row['annotations'] if a['label'] == 'weaken']
    return {**score(before, after, spans, targets, 48000), 'arrival': 'Ideal zero-compute; not recorded native arrival.'}


def new_meeting():
    protocol = read(HERE/'protocol.json')
    trace = read(HERE/'recorded-events.json')
    local = read(HERE/'local-diagnosis.json')
    phase = local['matched_phase']
    q = np.loadtxt(HERE/'data'/f"phase-{phase['origin_mod32000']}"/'queries.csv', delimiter=',', ndmin=2)
    p = probabilities(q)
    info = read(ROOT/'build/reports/meeting-07b63f3c-b20-v1/listen/recording.json')
    blocks = []
    with zipfile.ZipFile(ROOT/info['source_zip']) as z:
        for segment in info['segments']:
            blocks.extend(json.loads(z.read('Hearlo-effect-sample/'+segment['directory']+'/timeline.json'))['audio_blocks'])
    ticks = np.array([b['gain_recorded_host_time'] for b in blocks])
    replies = {e['request_id']: e for e in trace['replies']}
    origin = protocol['source_start']
    cursors = {}
    for reply in replies.values():
        i = np.searchsorted(ticks, reply['observed_host_time'], side='right')-1
        if i < 0:
            continue
        played = blocks[i]['source_start']+blocks[i]['frames']-origin
        cursors[reply['analysis_end']-phase['stream_first_analysis_sample']] = (played, played+4800)
    commands = {(d['source_start'], d['source_end']): d for d in trace['commands']}
    for event in trace['candidates']:
        end = replies[event['request_id']]['analysis_end']-phase['stream_first_analysis_sample']
        played, captured = cursors[end]
        d = commands[event['source_start'], event['source_end']]
        assert (played+origin, captured+origin) == (d['played_cursor'], d['captured_cursor'])
    clock_shift = protocol['analysis_source_origin']+3*phase['stream_first_analysis_sample']-96-origin
    before, after, old_commands, new_commands = masks(q[:, :2], p, info['frames'], rate=48000, clock_shift=clock_shift, cursors=cursors)
    manifest = read(ROOT/'datasets/2026-11-11-b20-v1/manifests/boundary-priority-v1.json')
    targets = [(row['id'], a['start'], a['end']) for row in manifest['saved'].values() for a in row['annotations'] if a['label'] == 'weaken']
    result = score(before, after, [], targets, 48000)
    result.update(arrival='Original reply consumption clocks; cursor reconstruction exact on all 368 recorded commands.',
                  baseline_commands=len(old_commands), candidate_commands=len(new_commands), known_keep_seconds=0,
                  whole_recording_parity=False)
    (HERE/'continuation-commands.json').write_text(json.dumps({'baseline': old_commands, 'candidate': new_commands}, indent=2)+'\n')
    return result


def main():
    dev, old, new = development(), old_meeting(), new_meeting()
    passed = dev['additional_known_keep_ms'] == old['additional_known_keep_ms'] == 0 and dev['after_half'] >= dev['before_half'] and old['after_half'] >= old['before_half']
    result = {'passed': passed, 'dev': dev, 'old_meeting': old, 'new_meeting': new,
              'candidate': 'strict entry / adjacent two-cell continuation', 'training': False, 'new_inference': False,
              'code_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in (Path(__file__), ROOT/'Tools/DetectorReplay/confirmed_continuation.py', HERE/'continuation-protocol.json')}}
    (HERE/'continuation-result.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({**result, 'dev': {k:v for k,v in dev.items() if k != 'rows'}}, indent=2))


if __name__ == '__main__':
    main()
