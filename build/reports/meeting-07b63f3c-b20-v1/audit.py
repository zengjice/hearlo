"""Separate model coverage, arrival clipping and waveform discontinuities.

One fixed 3 ms in-interval fade is a causal same-command diagnostic, not a
new model run or product release. Do not turn predicted spans into labels.
"""
from pathlib import Path
import collections
import ctypes
import hashlib
import json
import zipfile

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LIB = Path('/Volumes/Inbox/Hearlo/build/gravtice-instant-mute-b20/libHearloReplayCore.dylib')


def spans(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False].astype('i1'))).reshape(-1, 2)


def replay(decisions, source_start, n, instant):
    lib = ctypes.CDLL(str(LIB))
    ptr = ctypes.POINTER(ctypes.c_float)
    lib.hearlo_replay_create.argtypes = [ctypes.c_uint32] * 4
    lib.hearlo_replay_create.restype = ctypes.c_void_p
    lib.hearlo_replay_destroy.argtypes = [ctypes.c_void_p]
    lib.hearlo_replay_submit.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_float]
    lib.hearlo_replay_submit.restype = ctypes.c_int
    lib.hearlo_replay_submit_for_model.argtypes = lib.hearlo_replay_submit.argtypes + [ctypes.c_int]
    lib.hearlo_replay_submit_for_model.restype = ctypes.c_int
    lib.hearlo_replay_process.argtypes = [ctypes.c_void_p, ptr, ptr, ctypes.c_uint32]
    origin = source_start - 4800
    events = collections.defaultdict(list)
    for d in decisions:
        assert (d['captured_cursor'] - origin) % 960 == 0
        assert d['captured_cursor'] - d['played_cursor'] == 4800
        events[d['captured_cursor'] - origin].append(d)
    context = lib.hearlo_replay_create(48000, 4800, 144, 144)
    assert context
    one, output, gain = np.ones(960, 'float32'), np.empty(960, 'float32'), np.ones(n, 'float32')
    consumed = 0
    try:
        for cursor in range(0, n + 9600, 960):
            for d in events.get(cursor, []):
                args = (context, d['source_start'] - origin, d['source_end'] - origin, 0.0)
                accepted = lib.hearlo_replay_submit_for_model(*args, 1) if instant else lib.hearlo_replay_submit(*args)
                assert accepted
                consumed += 1
            lib.hearlo_replay_process(context, one.ctypes.data_as(ptr), output.ctypes.data_as(ptr), 960)
            source_offset = cursor - 9600
            lo, hi = max(0, source_offset), min(n, source_offset + 960)
            if hi > lo:
                gain[lo:hi] = output[lo - source_offset:hi - source_offset]
    finally:
        lib.hearlo_replay_destroy(context)
    assert consumed == len(decisions)
    return gain


def main():
    info = json.loads((HERE / 'listen/recording.json').read_text())
    n, start = info['frames'], info['segments'][0]['source_start']
    decisions, events, blocks, gains = [], [], [], []
    with zipfile.ZipFile(ROOT / info['source_zip']) as z:
        for segment in info['segments']:
            folder = 'Hearlo-effect-sample/' + segment['directory'] + '/'
            t = json.loads(z.read(folder + 'timeline.json'))
            decisions.extend(t['playback_decisions']); events.extend(t['model_events'])
            blocks.extend(t['audio_blocks'])
            gains.append(np.frombuffer(z.read(folder + 'gain.f32'), dtype='<f4'))
    recorded = np.concatenate(gains)
    predicted, timely = np.zeros(n, bool), np.zeros(n, bool)
    for d in decisions:
        assert d['status'] == 'accepted' and d['epoch'] == d['revision'] == 1
        lo, hi = max(0, d['source_start'] - start), min(n, d['source_end'] - start)
        predicted[lo:hi] = True
        timely[max(lo, d['played_cursor'] - start):hi] = True
    assert np.array_equal(timely, recorded == 0)
    native = replay(decisions, start, n, instant=True)
    assert np.array_equal(native, recorded)
    candidate = replay(decisions, start, n, instant=False)
    assert np.all(candidate[~timely] == 1) and np.all((candidate >= 0) & (candidate <= 1))
    x, rate = sf.read(HERE / 'data/audio/original.wav', dtype='float32', always_2d=True)
    y, _ = sf.read(HERE / 'data/audio/b20-processed.wav', dtype='float32', always_2d=True)
    assert rate == 48000 and np.array_equal(x * recorded[:, None], y)
    out = x * candidate[:, None]
    audio_path = HERE / 'data/audio/declick-3ms.wav'
    sf.write(audio_path, out, rate, subtype='FLOAT')
    roundtrip, _ = sf.read(audio_path, dtype='float32', always_2d=True)
    assert np.array_equal(out, roundtrip)
    edges = np.flatnonzero(np.diff(recorded))
    edge_rows = []
    for i in edges:
        def jump(pcm): return float(np.max(abs(pcm[i+1] - pcm[i])))
        edge_rows.append({'sec': (int(i)+1)/48000, 'source_jump': jump(x),
                          'b20_jump': jump(y), 'candidate_jump': jump(out)})
    adjacent_gaps = []
    ranges = spans(predicted)
    for (_, previous_end), (next_start, _) in zip(ranges, ranges[1:]):
        gap = int(next_start - previous_end)
        if gap <= 4800:
            adjacent_gaps.append({'start_sec': int(previous_end)/48000, 'end_sec': int(next_start)/48000,
                                  'duration_ms': gap/48})
    replies = [e for e in events if e['kind'] == 'reply']
    assert all(e['mapped'] and not e['error'] for e in replies)
    assert all(b['processing_enabled'] and b['revision'] == 1 for b in blocks)
    result = {
        'source_zip_sha256': info['source_zip_sha256'], 'duration_sec': n/48000,
        'frozen_product': 'Build20 qwen-metal + instant mute; same Build17 single action head',
        'model_commands': len(decisions), 'candidate_events': sum(e['kind']=='candidate' for e in events),
        'predicted_union_sec': int(predicted.sum())/48000,
        'recorded_mute_sec': int(timely.sum())/48000,
        'executed_predicted_fraction': float(timely.sum()/predicted.sum()),
        'late_unexecuted_ms': int((predicted & ~timely).sum())/48,
        'partially_late_commands': sum(d['source_start']<d['played_cursor'] for d in decisions),
        'late_lost_ranges': [{'start_sec': int(a)/48000, 'duration_ms': int(b-a)/48}
                             for a,b in spans(predicted & ~timely)],
        'predicted_intervals': len(ranges), 'actual_mute_intervals': len(spans(timely)),
        'prediction_gaps_up_to_100ms': adjacent_gaps,
        'edge_count': len(edges), 'source_peak': float(np.max(abs(x))),
        'b20_peak': float(np.max(abs(y))),
        'largest_introduced_edges': sorted(edge_rows, key=lambda r: r['b20_jump']-r['source_jump'], reverse=True)[:10],
        'reply_count': len(replies), 'reply_errors': 0,
        'reply_rtt_p95_ms': float(np.percentile([e['round_trip_us']/1000 for e in replies],95)),
        'baseline_native_replay_exact': True,
        'candidate': {'policy': 'Same commands/arrivals, amplitude smoothstep to zero, 3ms attack/3ms release inside intervals; no gap filling.',
                      'audio': 'data/audio/declick-3ms.wav',
                      'sha256': hashlib.sha256(audio_path.read_bytes()).hexdigest(),
                      'zero_gain_sec': int((candidate == 0).sum())/48000,
                      'attenuated_sec': int((candidate < 1).sum())/48000,
                      'additional_affected_frames': int(((candidate<1)&~timely).sum()),
                      'largest_gain_step_b20': float(np.max(abs(np.diff(recorded)))),
                      'largest_gain_step_candidate': float(np.max(abs(np.diff(candidate)))),
                      'source_buffer_ms': 100, 'listening_confirmed': False, 'installed_in_product': False},
        'interpretation': 'No complete reference labels: recall, precision, target boundaries and normal-word harm cannot be scored. User estimated roughly 50% missed or poorly located. Low application loss does not prove model timing is always good: targets may already be suppressed upstream.',
        'training': False, 'new_inference': False, 'audio_uploaded': False,
    }
    (HERE / 'audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
