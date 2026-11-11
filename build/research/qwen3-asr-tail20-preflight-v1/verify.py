"""Independent head, source clock, label-oracle command/gain and state checks."""
from collections import Counter
from pathlib import Path
import json
import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoProcessor
import probe as p
import contract as c
import reference as math


def softmax(values):
    exp = np.exp(values - values.max(-1, keepdims=True))
    return exp / exp.sum(-1, keepdims=True)


def commands(job, source, trace, mode):
    hit = np.zeros(job['samples'], bool)
    keep = np.zeros_like(hit)
    for a, b, kind in job['source_action_spans']:
        if kind == 0:
            keep[a:b] = True
    positive = np.zeros_like(hit)
    for interval in source['long_targets']:
        positive[slice(*interval['selected_samples'])] = True
    bins = []
    for row in trace:
        for slot in range(4):
            a, b = row['end'] - 1280 + slot * 320, row['end'] - 960 + slot * 320
            selected = bool(positive[a:b].all() and not keep[a:b].any())
            hit[a:b] = selected
            bins.append((a, b, row['end'] / 16000 if mode == 'zero_compute' else row['available_at'], selected))
    changes = np.diff(np.r_[False, hit, False].astype(np.int8))
    starts, ends = np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)
    result = []
    for a, b, ready, chosen in bins:
        if not chosen:
            continue
        first = int(starts[int(np.searchsorted(ends, b - 1, side='right'))])
        if b - first >= 480:
            result.append({'start': max(first, b - 1600), 'end': b, 'available_at': ready, 'gain': 10 ** (-18 / 20)})
    return result


def main():
    plan = p.check()
    forward, result = p.read(p.HERE / 'forward.json'), p.read(p.HERE / 'execution.json')
    ledger = [json.loads(line) for line in (p.HERE / 'calls.jsonl').read_text().splitlines()]
    counts = Counter(row['kind'] + '_' + row['device'] for row in ledger)
    assert dict(counts) == forward['actual_calls'] == result['actual_calls']
    assert counts == {k: plan['planned_calls'][k] for k in ('head_only_cpu', 'head_only_mps', 'pipeline_cpu', 'pipeline_mps')}
    assert [r['started_call'] for r in ledger] == list(range(1, 305))
    state = torch.load(p.HERE / 'head-random.pt', map_location='cpu', weights_only=True)
    assert len(state) == 32 and sum(v.numel() for v in state.values()) == 143828
    assert {k: p.digest(v.numpy()) for k, v in state.items()} == plan['head_state_sha256'] == forward['head_state_sha256']
    with safe_open(p.ASSETS / 'model.safetensors', framework='pt', device='cpu') as checkpoint:
        keys = [k for k in checkpoint.keys() if k.startswith(('model.audio_tower.', 'model.multi_modal_projector.'))]
        assert len(keys) == 301
        assert {k[len('model.'):]: p.digest(checkpoint.get_tensor(k).float().numpy()) for k in keys} == forward['body_state_sha256']
    state = {k: v.numpy().astype(np.float64) for k, v in state.items()}
    assert forward['body_states_unchanged'] == result['body_states_unchanged'] == 301
    assert forward['head_states_unchanged'] == result['head_states_unchanged'] == 32
    maximum, logit_rows = 0., 0
    reference_cpu = {}
    for row in forward['records']:
        if row['phase'] == 'warmup':
            continue
        assert p.sha(row['file']) == row['sha256']
        with np.load(row['file'], allow_pickle=False) as saved:
            arrays = {k: saved[k].copy() for k in saved.files}
        values = arrays['features']; calculated = math.independent_head(values, state)
        prefixes = ('cpu_', 'mps_') if row['phase'] == 'head_math' else ('',) if row['phase'] == 'causality' else ('logits_',)
        for prefix in prefixes:
            for task, expected in calculated.items():
                actual = arrays[prefix + task]
                delta = float(abs(actual - expected).max()); assert delta <= .0001
                maximum = max(maximum, delta); logit_rows += int(np.prod(actual.shape[:-1]))
        if row['phase'] == 'head_math':
            source = next(r for r in plan['snapshots'] if Path(r['path']).stem == row['id'])
            with np.load(source['path'], allow_pickle=False) as old:
                expected = c.pack_numpy(old['audio'], row['last_real_index'])
                np.testing.assert_array_equal(expected, values)
            if row['last_real_index'] == 25 and not reference_cpu:
                reference_cpu = {task: arrays['cpu_' + task] for task in ('action', 'pool')}
        elif row['phase'] == 'causality':
            for task in ('action', 'pool'):
                np.testing.assert_array_equal(arrays[task][:, :row['cut']], reference_cpu[task][:, :row['cut']])
        elif row['phase'] == 'reference':
            with np.load(p.PREFIX / 'arrays' / (row['id'] + '-cpu.npz'), allow_pickle=False) as old:
                assert p.parity(values[0].T, old['audio']) == row['parity']
    processor = AutoProcessor.from_pretrained(p.ASSETS, local_files_only=True)
    total_prefixes, newest = 0, []
    for job in plan['stream_jobs']:
        raw = p.pcm(job['path']); trace = forward['stream'][job['id']]
        assert trace == p.read(p.HERE / f'trace-{job["id"]}.json')
        assert len(trace) == job['samples'] // 1280 and [r['end'] for r in trace] == list(range(1280, len(trace) * 1280 + 1, 1280))
        for row in trace:
            assert p.sha(row['file']) == row['sha256']
            segment = raw[max(0, row['end'] - 32000):row['end']].copy()
            assert p.digest(segment) == row['raw_sha256']
            inputs = processor.apply_transcription_request(audio=segment.astype(np.float32) / 32768, prompt=p.PROMPT, return_tensors='pt')
            assert {k: {'shape': list(v.shape), 'sha256': p.digest(v.numpy())} for k, v in inputs.items()} == row['inputs']
            assert row['nominal_arrival_clock'] == row['source_zero_clock'] + row['end'] / 16000
            assert row['start_clock'] + 1e-6 >= row['nominal_arrival_clock']
            assert row['compute_seconds'] == row['finish_clock'] - row['start_clock']
            assert row['available_at'] == row['finish_clock'] - row['source_zero_clock']
            assert row['queue_seconds'] == max(0., row['start_clock'] - row['nominal_arrival_clock'])
            with np.load(row['file'], allow_pickle=False) as saved:
                features = saved['features'].copy()
                assert (features[:, :, :25 - row['last_real_index']] == 0).all()
                calculated = math.independent_head(features, state)
                for task, expected in calculated.items():
                    delta = float(abs(expected - saved['logits_' + task]).max()); assert delta <= .0001
                    maximum = max(maximum, delta); logit_rows += int(np.prod(expected.shape[:-1]))
                    assert float(abs(softmax(expected) - saved['prob_' + task]).max()) <= .0001
            for slot, cell in enumerate(row['cells']):
                assert cell['cell_start'] == row['end'] - 1280 + slot * 320
                assert cell['cell_end'] == row['end'] - 960 + slot * 320
                assert cell['oldest_source_age'] == row['available_at'] - cell['cell_start'] / 16000
                assert cell['center_age'] == row['available_at'] - (cell['cell_start'] + cell['cell_end']) / 32000
            newest.append(row['cells'][-1]['oldest_source_age']); total_prefixes += 1
    assert total_prefixes == 267 and logit_rows == 62608
    assert list(map(float, np.percentile(newest, (50, 95, 100)))) == result['newest_bin_oldest_source_age_p50_p95_max']
    gold = p.read(p.BASE / 'chinese-hubert-usage-head-quality-v1/dataset.json')
    clocks = {j['gold_job']: j for j in plan['stream_jobs']}
    gain_count, max_gain = 0, 0.
    for mode in ('zero_compute', 'measured'):
        oracle = p.read(p.HERE / f'oracle-{mode}.json')
        assert len(oracle['records']) == 49
        for record in oracle['records']:
            job = gold['jobs'][record['job']]
            expected_commands = commands(job, clocks[job['id']], forward['stream'][clocks[job['id']]['id']], mode) if job['id'] in clocks else []
            assert expected_commands == record['commands']
            expected = math.independent_gain(job['samples'], expected_commands)
            with np.load(record['file'], allow_pickle=False) as saved:
                actual = saved['gain'].copy()
            delta = float(abs(actual - expected).max()); assert delta <= 1e-6
            max_gain = max(max_gain, delta); gain_count += len(actual)
            np.testing.assert_array_equal(actual <= 10 ** (-6 / 20), expected <= 10 ** (-6 / 20))
            np.testing.assert_array_equal(actual < 1 - 1e-6, expected < 1 - 1e-6)
            assert p.score(expected, job) == record['score']
            covered = np.zeros(len(expected), bool)
            protection = np.zeros(len(expected), bool)
            for a, b, kind in job['source_action_spans']:
                assert kind in (0, 1)
                covered[a:b] = True
                if kind == 0:
                    protection[a:b] = True
            six = expected <= 10 ** (-6 / 20)
            lowered = expected < 1 - 1e-6
            assert record['score']['source_keep_any_samples'] == int((lowered & protection).sum())
            assert record['score']['unknown_any_samples'] == int((lowered & ~covered).sum())
            interval_lookup = {r['candidate_id']: r for r in job['intervals']}
            for target in record['score']['targets']:
                first, last = interval_lookup[target['id']]['selected_samples']
                fraction = int(six[first:last].sum()) / (last - first)
                neighbor = int((six & protection)[max(0, first - 3200):min(len(six), last + 3200)].sum())
                assert target['six_db_fraction'] == fraction
                assert target['clean_effective'] == (fraction >= .5 and neighbor == 0)
        longs = [r for record in oracle['records'] for r in record['score']['targets'] if r['long']]
        assert len(longs) == 4 and oracle['long_clean_effective'] == sum(r['clean_effective'] for r in longs)
    timed = p.read(p.HERE / 'oracle-measured.json')
    checks = {'latest_bin_age_p95_within100ms': float(np.percentile(newest, 95)) <= .1,
        'timed_oracle_long_clean_at_least_three': timed['long_clean_effective'] >= 3,
        'oracle_keep_zero': timed['keep_intervals_attenuated'] == timed['source_keep_any_samples'] == 0,
        'oracle_unknown_zero': timed['unknown_any_samples'] == 0}
    assert result['checks'] == checks and result['f0_screen_passed'] == all(checks.values())
    assert result['optimizer_updates'] == 0 and result['quality_accepted'] is result['realtime_accepted'] is result['product_model_enabled'] is False
    p.check()
    p.save(p.HERE / 'verification.json', {'passed': True, 'stream_prefixes_verified': total_prefixes,
        'independent_head_logit_rows': logit_rows, 'maximum_head_error': maximum,
        'native_gain_samples_verified': gain_count, 'maximum_gain_error': max_gain,
        'body_states_unchanged': 301, 'head_states_unchanged': 32, 'f0_screen_passed': all(checks.values()),
        'new_encoder_calls': 0, 'new_head_calls': 0, 'optimizer_updates': 0, 'quality_accepted': False,
        'source_sha256': {str(p.HERE / name): p.sha(p.HERE / name) for name in ('protocol.json', 'forward.json', 'execution.json',
            'head-random.pt', 'calls.jsonl', 'oracle-zero_compute.json', 'oracle-measured.json', 'verify.py')}})
    print({'verified': True, 'f0_screen_passed': all(checks.values()), 'prefixes': total_prefixes,
        'logit_rows': logit_rows, 'maximum_head_error': maximum, 'gain_samples': gain_count}, flush=True)


if __name__ == '__main__':
    main()
