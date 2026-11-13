"""Verify saved replay output without repeating GPU inference."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PRIOR = ROOT / 'build/research/qwen-b20-onset-adaptation-v1'


def read(path): return json.loads(path.read_text())


def main():
    spec = importlib.util.spec_from_file_location('final_gain_api', ROOT / 'build/reports/continuous-mute-build21-v1/verify_gain.py')
    helper = importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)
    current, old = helper.library('gravtice-onset-adapted-b22'), helper.library('gravtice-continuous-mute-b21')
    trace = read(HERE / 'native-replay/inference.json')
    assert not trace['failure'] and trace['backend'] == 'ggml-metal-f32' and trace['requests'] == trace['completed']
    assert not any(trace[k] for k in ('timed_out','failed_requests','analysis_dropped48','analysis_skipped48','unmapped_spans','expired_spans','rejected_spans'))
    actual = np.fromfile(HERE / 'native-replay/gain48.f32', dtype='<f4')
    expected, mask = helper.replay(current, trace['playback_decisions'], len(actual))
    assert len(actual) == 5561280 and np.array_equal(actual, expected) and np.all(actual[~mask] == 1)
    assert all(r['gain_curve'] == 'amplitude' and r['attack_frames48'] == r['release_frames48'] == 144 for r in trace['playback_decisions'])
    timing = [r['round_trip_us'] / 1000 for r in trace['reply_timings']]
    sys.path.insert(0, str(PRIOR))
    import common as c
    spec = importlib.util.spec_from_file_location('final_command_clock', ROOT / 'build/research/qwen-mute-tail-v1/evaluate.py')
    clock = importlib.util.module_from_spec(spec); spec.loader.exec_module(clock)
    previous = ROOT / 'build/research/meeting-primary-adaptation-v1'
    cache = c.engine.Cache(previous / 'native/meeting')
    supervision = read(ROOT / 'datasets/2026-11-10-v1/manifests/meeting-ec32e540.json')['source_supervision']
    n = max(r['end'] for r in supervision)
    commands = clock.commands_for(cache, np.load(PRIOR / 'train-logits/meeting.npz')['logits'], n)
    before, allowed = helper.replay(old, commands, n)
    after, _ = helper.replay(current, commands, n)
    keep = np.zeros(n, bool)
    for r in supervision:
        if r['label'] == 'keep': keep[r['start']:r['end']] = True
    assert np.all(after <= before + 1e-7) and np.all(after[~allowed] == 1) and np.array_equal(after[keep], before[keep])
    result = read(HERE / 'gain-verification.json')
    assert 'native_product' not in result
    result['old_meeting_known_normal_gain_changed_samples'] = 0
    result['native_product'] = {'fixed_arrival_gain_exact': True, 'request_round_trip_p95_ms': float(np.percentile(timing, 95)),
        'outside_accepted_intervals_changed_samples': 0, 'physical_latency_measured': False,
        **{k: trace[k] for k in ('requests','completed','accepted_spans','backpressure_pauses','silence_pauses','fixed_output_delay_frames48')}}
    (HERE / 'gain-verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(result['native_product'], flush=True)


if __name__ == '__main__': main()
