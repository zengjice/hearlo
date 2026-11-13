"""Bind human feedback and isolate timing losses with unchanged native commands."""
from collections import Counter
from pathlib import Path
import hashlib
import importlib.util
import json

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATASET = ROOT / 'datasets/2026-11-11-b20-v1'


def read(path): return json.loads(path.read_text())
def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()
def save(path, value):
    raw = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    with path.open('x') as f: f.write(raw)
def intervals(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]
def gaps(gain):
    spans = intervals(gain <= 10**(-6/20))
    return [(end, start) for (_, end), (start, _) in zip(spans, spans[1:]) if start-end <= 4800]


def main():
    feedback_path = HERE / 'full-feedback/cf2c5a722cb4c1e900654770625ab30ed2d5f4587cb82e83eb4d07900769c80c.json'
    feedback, manifest = read(feedback_path), read(HERE / 'full-listening.json')
    assert sha(feedback_path) == feedback_path.stem
    assert feedback['build'] == 22 and feedback['listened']
    assert feedback['package_sha256'] == sha(HERE / 'full-listening.json')
    assert feedback['native_trace_sha256'] == sha(HERE / 'native-replay/inference.json')
    assert feedback['model_sha256'] == manifest['model_sha256']
    assert feedback['source_zip_sha256'] == sha(DATASET / 'recording.zip')
    for key, row in manifest['audio'].items():
        assert sha(ROOT / row['path']) == row['sha256'] == feedback['audio_sha256'][key]
    evidence = DATASET / 'evidence/build22-listening-v1'
    evidence.mkdir(exist_ok=False)
    for path in (feedback_path, HERE / 'full-listening.json', HERE / 'listening-preparation.json'):
        (evidence / path.name).write_bytes(path.read_bytes())
        assert sha(evidence / path.name) == sha(path)
    source, rate = sf.read(ROOT / manifest['audio']['original']['path'], dtype='float32', always_2d=True)
    audio, output_rate = sf.read(ROOT / manifest['audio']['candidate']['path'], dtype='float32', always_2d=True)
    gain = np.fromfile(HERE / 'native-replay/gain48.f32', dtype='<f4')
    assert rate == output_rate == 48000 and np.array_equal(audio, source * gain[:, None])
    trace = read(HERE / 'native-replay/inference.json')
    commands = trace['playback_decisions']
    replies = {r['request_id']: r for r in trace['model_events'] if r['kind'] == 'reply'}
    candidates = {(r['source_start'], r['source_end']): r for r in trace['model_events'] if r['kind'] == 'candidate'}
    assert len(candidates) == len(commands) == len({(r['source_start'],r['source_end']) for r in commands})
    spec = importlib.util.spec_from_file_location('feedback_native_replay', ROOT / 'build/reports/continuous-mute-build21-v1/verify_gain.py')
    replay = importlib.util.module_from_spec(spec); spec.loader.exec_module(replay)
    lib = replay.library('gravtice-onset-adapted-b22')
    actual, _ = replay.replay(lib, commands, len(source))
    assert np.array_equal(gain, actual)
    # A diagnostic upper bound: the exact same decisions at input availability,
    # zero service/IPC time, retaining the native 20 ms playback quantum.
    ideal_commands, union = [], np.zeros(len(source), bool)
    for d in commands:
        event = candidates[d['source_start'], d['source_end']]
        reply = replies[event['request_id']]
        available = reply['source_end'] + 96  # AnalysisFeed FIR correction, once.
        assert available % 960 == 0 and available <= d['captured_cursor']
        assert d['source_end'] <= available
        ideal_commands.append({**d, 'captured_cursor': available, 'played_cursor': max(0, available-4800)})
        union[d['source_start']:d['source_end']] = True
    ideal_commands.sort(key=lambda r: (r['captured_cursor'], r['source_start'], r['source_end']))
    ideal, _ = replay.replay(lib, ideal_commands, len(source))
    assert np.all(ideal[~union] == 1)
    results = []
    for a, b in gaps(gain):
        right = next(d for d in commands if d['source_end'] > b and d['played_cursor'] <= b and d['source_start'] <= b)
        event = candidates[right['source_start'], right['source_end']]
        reply = replies[event['request_id']]
        covered = bool(union[a:b].all())
        peak = float(ideal[a:b].max())
        results.append({'start_sec': a/48000, 'end_sec': b/48000, 'duration_ms': (b-a)/48,
            'fully_inside_eventual_predicted_union': covered,
            'category': 'timing_recovery' if covered else 'prediction_gap_or_edge',
            'actual_peak_gain': float(gain[a:b].max()), 'zero_cost_peak_gain': peak,
            'zero_cost_closes_deep_gap': peak <= 10**(-6/20),
            'output_peak': float(np.abs(audio[a:b]).max()),
            'next_command_start_sec': right['source_start']/48000,
            'next_command_applied_cursor_sec': right['played_cursor']/48000,
            'next_command_earliest_cursor_sec': max(0, reply['source_end']+96-4800)/48000,
            'next_request_round_trip_ms': reply['round_trip_us']/1000,
            'next_request_service_ms': reply['service_us']/1000,
            'next_request_consumer_wait_ms': reply['consumer_wait_us']/1000})
    periodic = []
    timing_starts = [round(r['start_sec']*48000) for r in results if r['category']=='timing_recovery']
    for a, b in zip(timing_starts, timing_starts[1:]):
        if b-a == 3840: periodic.append([a/48000, b/48000])
    report = {'schema':'hearlo-build22-feedback-timing-audit-v1', 'feedback_sha256':sha(feedback_path),
        'model_sha256':manifest['model_sha256'], 'audio_sha256':manifest['audio']['candidate']['sha256'],
        'native_trace_sha256':sha(HERE/'native-replay/inference.json'),
        'feedback':{k:feedback[k] for k in ('filler','normal_content','transition','notes','position_sec')},
        'source_times_recorded_gain_exact':True,'recorded_gain_native_replay_exact':True,
        'full_scale_clipped_samples':int((np.abs(audio)>=1).sum()),
        'gain_steps_over_3ms_bound':int((np.abs(np.diff(gain))>1.5/144+1e-6).sum()),
        'short_recoveries_count':len(results),'categories':dict(Counter(r['category'] for r in results)),
        'five_ms_recoveries':sum(r['duration_ms']==5 for r in results),
        'eighty_ms_repeat_pairs':len(periodic), 'eighty_ms_repeat_ranges':periodic,
        'zero_cost_closes_count':sum(r['zero_cost_closes_deep_gap'] for r in results),
        'zero_cost_residual_short_gaps':len(gaps(ideal)), 'rows':results,
        'control_scope':'Same accepted ranges, zero compute/IPC cost at observed-input availability. Diagnostic only; not achievable latency or a proposed playback implementation.',
        'limits':['Not listening-confirmed per timestamp','Short prediction gaps may contain normal speech','Earlier execution can deepen existing mistaken predictions; union preservation alone is not quality acceptance'],
        'new_model_run':False,'new_training':False,'product_changed':False,'quality_accepted':False,
        'whole_recording_listened_assumed':False,'transition_unanswered':feedback['transition']=='',
        'original_boundary_gate_failed':True}
    save(HERE/'feedback-timing-audit.json',report)
    (evidence/'feedback-timing-audit.json').write_bytes((HERE/'feedback-timing-audit.json').read_bytes())
    resolution={'schema':'hearlo-build22-listening-resolution-v1','build':22,
        'feedback_sha256':sha(feedback_path),'feedback_file':str(feedback_path.relative_to(ROOT)),
        'source_zip_sha256':feedback['source_zip_sha256'],'audio_sha256':feedback['audio_sha256'],
        'filler':'less','normal_content':'no','transition':None,'notes':feedback['notes'],
        'decision':'Keep Build22 trial benefit; audible filler tremor unresolved. Prioritize timing/continuity diagnosis before retraining or fade expansion.',
        'timing_audit':str((HERE/'feedback-timing-audit.json').relative_to(ROOT)),
        'new_training_labels':False,'whole_recording_listened_assumed':False,
        'independent_blind_evaluation':False,'quality_accepted':False}
    save(DATASET/'manifests/build22-listening-v1.json',resolution)
    print({k:v for k,v in report.items() if k not in ('rows','eighty_ms_repeat_ranges')},flush=True)
    print('later timing examples', [r for r in results if r['start_sec']>=95 and r['category']=='timing_recovery'][:5],flush=True)


if __name__=='__main__': main()
