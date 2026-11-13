from pathlib import Path
import hashlib
import importlib.util
import json
import sys

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PRIOR = ROOT / 'build/research/qwen-b20-onset-adaptation-v1'
OUT = Path('/Volumes/Inbox/Hearlo/experiments/onset-adapted-build22-v1')


def read(path): return json.loads(path.read_text())
def sha(path):
    with path.open('rb') as stream: return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    spec = importlib.util.spec_from_file_location('mute_gain', ROOT / 'build/reports/continuous-mute-build21-v1/verify_gain.py')
    helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)
    current = helper.library('gravtice-onset-adapted-b22')
    old = helper.library('gravtice-continuous-mute-b21')
    commands = read(PRIOR / 'candidate-commands.json')
    gain, mask = helper.replay(current, commands, 5561280)
    baseline = np.fromfile(PRIOR / 'data/candidate-gain48.f32', dtype='<f4')
    assert np.all(gain <= baseline + 1e-7) and np.all(gain[~mask] == 1)
    changed = gain != baseline
    edges = np.flatnonzero(np.diff(np.r_[False, changed, False].astype(np.int8)))
    ranges = [[float(a / 48000), float(b / 48000)] for a, b in zip(edges[::2], edges[1::2])]
    assert ranges and all(24.97 <= a < b <= 24.99 for a, b in ranges), ranges
    # The two already-late joins intentionally remain unchanged.
    for start, end in [(95.7, 95.84), (96.37, 96.50)]:
        assert np.array_equal(gain[int(start*48000):int(end*48000)], baseline[int(start*48000):int(end*48000)])
    non_mute = []
    for qwen in (0, 1):
        for name, target in [('gentle', float(np.float32(10**(-9/20)))), ('strong', float(np.float32(10**(-18/20))))]:
            before, _ = helper.replay(old, commands, len(gain), target, qwen)
            after, _ = helper.replay(current, commands, len(gain), target, qwen)
            assert np.array_equal(before, after)
            non_mute.append({'qwen': bool(qwen), 'strength': name, 'same_command_envelope_exact': True})
    sys.path.insert(0, str(PRIOR))
    import common as c
    spec = importlib.util.spec_from_file_location('tail_command_clock', ROOT / 'build/research/qwen-mute-tail-v1/evaluate.py')
    clocks = importlib.util.module_from_spec(spec); spec.loader.exec_module(clocks)
    contexts = []
    for r in read(c.VIEW / 'manifest.json')['train']:
        contexts.append((str(r['id']), r['job'], r['samples16'] * 3, r['cache'], PRIOR / f"train-logits/{r['id']}.npz"))
    dataset = ROOT / 'datasets/2026-11-10-v1'
    for r in read(dataset / 'manifests/qwen-exposed-dev.json')['contexts']:
        contexts.append((str(r['id']), r['source_context'], len(np.load(dataset / r['input']['file'])['quantized_PCM']) * 3,
            ROOT / f"build/research/meeting-primary-adaptation-v1/native/dev-{r['id']}", PRIOR / f"post-listening-dev-logits/{r['id']}.npz"))
    regression = []
    for key, job, n, path, file in contexts:
        cache = c.engine.Cache(path)
        decisions = clocks.commands_for(cache, np.load(file)['logits'], n)
        a, allowed = helper.replay(old, decisions, n)
        b, _ = helper.replay(current, decisions, n)
        known = np.zeros(n, bool)
        for lo, hi, label in job.get('source_safe_spans', []):
            if label == 0: known[lo*3:hi*3] = True
        for t in job.get('intervals', []):
            if t['default_action'] == 0:
                lo, hi = t['selected_samples']; known[lo*3:hi*3] = True
        assert np.all(b <= a + 1e-7) and np.all(b[~allowed] == 1)
        extra = int(((b < a - 1e-7) & known).sum())
        assert extra == 0, (key, extra)
        regression.append({'id': key, 'changed_samples': int((a != b).sum()), 'known_normal_gain_changed_samples': extra})
    OUT.mkdir(exist_ok=True)
    link = HERE / 'data'
    if not link.exists(): link.symlink_to(OUT, target_is_directory=True)
    source, rate = sf.read(ROOT / 'build/reports/meeting-07b63f3c-b20-v1/data/audio/original.wav', dtype='float32', always_2d=True)
    target = OUT / 'full-build22.wav'
    assert not target.exists()
    sf.write(target, source * gain[:, None], rate, subtype='FLOAT')
    decoded, decoded_rate = sf.read(target, dtype='float32', always_2d=True)
    assert rate == decoded_rate == 48000 and np.array_equal(decoded, source * gain[:, None])
    gain.tofile(OUT / 'full-gain48.f32')
    result = {'passed': True, 'frames': len(gain), 'source_buffer_ms': 100,
        'changed_from_audition_ranges_sec': ranges, 'changed_samples': int(changed.sum()),
        'outside_accepted_intervals_changed_samples': int((gain[~mask] != 1).sum()),
        'existing_331_contexts_known_normal_gain_changed_samples': 0, 'context_regression': regression,
        'late_joins_unchanged': True, 'non_mute_envelopes': non_mute,
        'audio_sha256': sha(target), 'model_sha256': sha(PRIOR / 'model.npz'), 'quality_accepted': False}
    native = HERE / 'native-replay/inference.json'
    if native.exists():
        trace = read(native)
        actual = np.fromfile(HERE / 'native-replay/gain48.f32', dtype='<f4')
        expected, allowed = helper.replay(current, trace['playback_decisions'], len(actual))
        assert np.array_equal(actual, expected) and np.all(actual[~allowed] == 1)
        timing = [r['round_trip_us'] / 1000 for r in trace['reply_timings']]
        result['native_product'] = {'fixed_arrival_gain_exact': True, 'request_round_trip_p95_ms': float(np.percentile(timing, 95)),
            **{k: trace[k] for k in ('requests', 'completed', 'accepted_spans', 'backpressure_pauses', 'silence_pauses', 'fixed_output_delay_frames48')}}
    with (HERE / 'gain-verification.json').open('x') as f: json.dump(result, f, indent=2); f.write('\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__': main()
