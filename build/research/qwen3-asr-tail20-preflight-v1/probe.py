"""Bounded random-head F0: one live source clock, no task fitting or audio capture."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from collections import Counter
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import sys
import time
import wave
import numpy as np
import torch
from transformers import AutoProcessor
from tail_model import TailHead, load_audio, fingerprint, pack
import contract as c
import reference as math

HERE = Path(__file__).resolve().parent
BASE, ROOT = HERE.parent, HERE.parents[2]
PREFIX = BASE / 'qwen3-asr-direct-prefix-v1'
ASSETS = BASE / 'qwen3-asr-0p6-v1/model-hf'
AUDIT = BASE / 'qwen3-asr-sequence-contract-audit-v1'
sys.path.insert(0, str(PREFIX))
from direct import geometry, PROMPT


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    with Path(path).open('x') as out:
        json.dump(value, out, ensure_ascii=False, indent=2); out.write('\n')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def pcm(path):
    with wave.open(str(path), 'rb') as stream:
        assert (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) == (1, 2, 16000)
        return np.frombuffer(stream.readframes(stream.getnframes()), '<i2').copy()


def npz(path, arrays):
    with Path(path).open('xb') as out:
        np.savez_compressed(out, **arrays)


def parity(actual, expected, absolute=.001, relative=.0001):
    delta = actual.astype(np.float64) - expected.astype(np.float64)
    maximum = float(abs(delta).max()); rms = float(np.linalg.norm(delta) / max(np.linalg.norm(expected), 1e-12))
    assert maximum <= absolute and rms <= relative, (maximum, rms)
    return {'max_abs': maximum, 'relative_rms': rms}


def prepare():
    assert read(AUDIT / 'verification.json')['passed']
    assert read(AUDIT / 'results.json')['decision'] == 'needs_explicit_structure_change_before_any_new_training'
    previous = read(BASE / 'qwen3-asr-long-target-regression-v2/protocol.json')
    gold = read(BASE / 'chinese-hubert-usage-head-quality-v1/dataset.json')
    jobs = []
    for old in previous['jobs']:
        if 'path' not in old:
            continue
        targets = [row for row in old['intervals'] if row['action'] == 1 and row['selected_samples'][1] - row['selected_samples'][0] >= 4800]
        if targets:
            original = next(row for row in gold['jobs'] if row.get('audio_sha256') == old['sha256'])
            jobs.append({**old, 'gold_job': original['id'], 'long_targets': targets})
    assert len(jobs) == 3 and sum(len(j['long_targets']) for j in jobs) == 4
    prefixes = sum(j['samples'] // 1280 for j in jobs)
    assert prefixes == 267
    refs = [j for j in read(PREFIX / 'protocol.json')['jobs'] if j['id'] in ('05', '11', '15')]
    assert len(refs) == 3
    snapshots = read(AUDIT / 'model-inventory.json')['small_full_sequence_snapshots']
    assert len(snapshots) == 13
    torch.manual_seed(24); head = TailHead().eval().requires_grad_(False)
    assert sum(p.numel() for p in head.parameters()) == 143828 and len(head.state_dict()) == 32
    with (HERE / 'head-random.pt').open('xb') as out:
        torch.save(head.state_dict(), out)
    paths = [HERE / n for n in ('contract.py', 'tail_model.py', 'reference.py', 'probe.py', 'verify.py', 'test_contract.py', 'tests.log', 'head-random.pt')]
    paths += [AUDIT / n for n in ('NEXT_EXPERIMENT.md', 'results.json', 'verification.json', 'model-inventory.json', 'label-census.json')]
    paths += [PREFIX / n for n in ('direct.py', 'study.py', 'protocol.json', 'restoration.json')]
    paths += [path for path in ASSETS.iterdir() if path.is_file()]
    paths += [Path(row['path']) for row in snapshots]
    paths += [Path(j['path']) for j in refs + jobs]
    paths += [PREFIX / 'arrays' / (j['id'] + '-cpu.npz') for j in refs]
    paths += [BASE / 'qwen3-asr-long-target-regression-v1/regression.py',
        BASE / 'qwen3-asr-long-target-regression-v2/protocol.json',
        BASE / 'chinese-hubert-usage-head-quality-v1/dataset.json',
        BASE / 'chinese-hubert-six-query-quality-v1/dataset.json',
        BASE / 'local-cnn-tcn-preflight-v1/model.py', BASE / 'local-cnn-tcn-preflight-v1/verify.py',
        BASE / 'acoustic-decision-timing-v1/diagnose.py',
        ROOT / 'Tools/AcousticBaseline/joint_action_policy.py', ROOT / 'Tools/AcousticBaseline/native_render.py',
        ROOT / 'build/debug/libHearloReplayCore.dylib']
    paths += list((ROOT / '.venv/lib/python3.12/site-packages/transformers/models/qwen3_asr').glob('*.py'))
    plan = {'source_sha256': {str(path): sha(path) for path in sorted(set(paths))},
        'architecture': 'Same official audio-only301state186376192parameterFP32/SDPA backbone,originalprocessor<=2s/80ms. Current-prefixsequence truncated at latest real center,leftzero26;newseed24random32state143828parametercausal64channelTCN outputs4source20msaction/pool bins. No language/vocabulary/transcript,training or quality claims.',
        'snapshots': snapshots, 'cpu_reference_jobs': refs, 'stream_jobs': jobs,
        'planned_calls': {'head_only_cpu': 15, 'head_only_mps': 13, 'pipeline_cpu': 3, 'pipeline_mps': 273,
                          'encoder_cpu': 3, 'encoder_mps': 273, 'stream_prefixes': prefixes},
        'model_scope': 'ThreeCPU05/11/15andthreeMPSreferences;threeMPSwarmups;all267prefixesof3actualpubliclong-targetclips at80ms cadence. Exactly13CPU/MPSheadonlysnapshotpairs and2extraCPUcausalitychanges. Everyforwardlogged beforecall;source267/21.36s+30msEOFkept,not full49-modelinference.',
        'clock': 'Freshprocessor+deviceinput+audio+head+softmax/CPUreadout+diagnosticfullfeaturecopy measured together. Source-zero/arrival/start/end recorded;queue wait andcold/growthincluded,none skipped. Head-only math and file compression occur outside compute but can affect subsequent real scheduling;no independent percentile addition. No physical playback/IPC proof.',
        'oracle': 'Only four reviewed long targets may select whole20msbins;allunknown/KEEPprotected. Original49goldjobs/24targets/26KEEP/seen-zero retained in score bookkeeping;only3longclips have new actual clocks. Other46 receive no oracle commands bydefinition,not modelprotection/timing evidence. Comparezero-computeandmeasured-availability C++gain/independentmath,original30msconfirm/100msbuffer/-18dB.',
        'decision': 'Numeric/source/state failures stop immediately. CandidateF0screen requires newest20msbin oldest-source-ageP95<=100ms across all267 actual requests AND at least3/4 long targets retain clean half>=6dB in timed label-oracle,with0known/unknown attenuation. This tests feasibility space,not randomheadquality;pass only permits later separatelyfrozenqualitytrial,never automatictrain/teacher/product.',
        'limits': {'wall_seconds': 180, 'artifact_bytes': 64 * 2**20, 'minimum_free_bytes': 6 * 2**30},
        'head_state_sha256': fingerprint(head), 'optimizer_updates': 0, 'quality_accepted': False,
        'realtime_accepted': False, 'product_model_enabled': False}
    save(HERE / 'protocol.json', plan)
    print({'frozen': True, 'head_parameters': 143828, 'stream_prefixes': prefixes, 'planned_calls': plan['planned_calls']}, flush=True)


def check():
    plan = read(HERE / 'protocol.json')
    for path, expected in plan['source_sha256'].items():
        assert sha(path) == expected, path
    assert shutil.disk_usage(HERE).free >= plan['limits']['minimum_free_bytes']
    return plan


def load_head():
    head = TailHead().eval().requires_grad_(False)
    head.load_state_dict(torch.load(HERE / 'head-random.pt', map_location='cpu', weights_only=True), strict=True)
    return head


def pipeline(model, head, processor, raw, device):
    if device == 'mps':
        torch.mps.synchronize()
    started = time.perf_counter()
    grid = geometry(len(raw))
    inputs = processor.apply_transcription_request(audio=raw.astype(np.float32) / 32768, prompt=PROMPT, return_tensors='pt')
    inputs_device = {k: v.to(device) for k, v in inputs.items()}
    sequence = model(inputs_device)
    assert sequence.shape == (grid['vectors'], 1024)
    features = pack(sequence, grid['vector_index'])
    logits = head(features)
    result = {'features': features.cpu().numpy().copy()}
    for task, value in logits.items():
        result['logits_' + task] = value.cpu().numpy().copy()
        result['prob_' + task] = value.softmax(-1).cpu().numpy().copy()
    if device == 'mps':
        torch.mps.synchronize()
    finished = time.perf_counter()
    metadata = {k: {'shape': list(v.shape), 'sha256': digest(v.numpy())} for k, v in inputs.items()}
    return result, {'start_clock': started, 'finish_clock': finished, 'compute_seconds': finished - started,
        'raw_sha256': digest(raw), 'inputs': metadata, 'last_real_index': grid['vector_index']}


def score(gain, job):
    n = len(gain); any_mask = gain < 1 - 1e-6; six = gain <= 10 ** (-6 / 20)
    keep = np.zeros(n, bool); known = np.zeros(n, bool)
    for first, last, label in job['source_action_spans']:
        known[first:last] = True
        if label == 0:
            keep[first:last] = True
    rows = []
    for interval in job['intervals']:
        if interval['action'] != 1:
            continue
        first, last = interval['selected_samples']
        fraction = float(six[first:last].mean())
        neighbor = int((six & keep)[max(0, first - 3200):min(n, last + 3200)].sum())
        rows.append({'id': interval['candidate_id'], 'long': last - first >= 4800,
            'six_db_fraction': fraction, 'neighbor_known_six_db_samples': neighbor, 'clean_effective': fraction >= .5 and neighbor == 0})
    return {'targets': rows, 'keep': [{'id': r['candidate_id'], 'any_attenuated_samples': int(any_mask[slice(*r['selected_samples'])].sum())}
                                    for r in job['intervals'] if r['action'] == 0],
        'source_keep_any_samples': int((any_mask & keep).sum()), 'unknown_any_samples': int((any_mask & ~known).sum())}


def oracle(plan, stream_records):
    sys.path.insert(0, str(ROOT / 'Tools/AcousticBaseline'))
    from joint_action_policy import ActionPolicy
    from native_render import load_core, render_gain
    gold = read(BASE / 'chinese-hubert-usage-head-quality-v1/dataset.json')
    mapping = read(BASE / 'chinese-hubert-six-query-quality-v1/dataset.json')['development']
    long_jobs = {j['gold_job']: j for j in plan['stream_jobs']}
    rows = []
    core = load_core(ROOT / 'build/debug/libHearloReplayCore.dylib')
    for mode in ('zero_compute', 'measured'):
        records = []
        for view in mapping:
            job = gold['jobs'][view['job']]; commands = []
            if job['id'] in long_jobs:
                source = long_jobs[job['id']]
                targets = [r['selected_samples'] for r in source['long_targets']]
                protected = [(a, b) for a, b, kind in job['source_action_spans'] if kind == 0]
                policy = ActionPolicy(.995)
                for record in stream_records[source['id']]:
                    cells = c.cells(record['end'])
                    allow = [c.positive_bin(r['cell_start'], r['cell_end'], targets, protected) for r in cells]
                    binary = np.array([[not value, value] for value in allow], np.float64)
                    ready = record['end'] / 16000 if mode == 'zero_compute' else record['available_at']
                    commands.extend(policy.push(cells, binary, ready))
            gain = render_gain(job['samples'], commands, core)
            expected = math.independent_gain(job['samples'], commands)
            assert float(abs(gain - expected).max()) <= 1e-6
            np.testing.assert_array_equal(gain <= 10 ** (-6 / 20), expected <= 10 ** (-6 / 20))
            np.testing.assert_array_equal(gain < 1 - 1e-6, expected < 1 - 1e-6)
            path = HERE / 'oracle' / f'{mode}-{job["id"]}.npz'
            npz(path, {'gain': gain})
            records.append({'job': job['id'], 'commands': commands, 'score': score(gain, job), 'file': str(path), 'sha256': sha(path),
                'new_model_clock_measured': job['id'] in long_jobs})
        longs = [r for record in records for r in record['score']['targets'] if r['long']]
        keeps = [r for record in records for r in record['score']['keep']]
        assert (len(records), len(longs), len(keeps)) == (49, 4, 26)
        result = {'mode': mode, 'records': records, 'long_clean_effective': sum(r['clean_effective'] for r in longs),
            'keep_intervals_attenuated': sum(r['any_attenuated_samples'] > 0 for r in keeps),
            'source_keep_any_samples': sum(r['score']['source_keep_any_samples'] for r in records),
            'unknown_any_samples': sum(r['score']['unknown_any_samples'] for r in records),
            'qualification': 'Label-assisted timing/gain space only. 46unmeasuredjobs have no oraclecommands bydefinition;not model-quality/protection/latency proof.',
            'quality_accepted': False}
        save(HERE / f'oracle-{mode}.json', result); rows.append(result)
    return rows


def run():
    plan = check()
    assert os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') in (None, '0')
    assert not (HERE / 'calls.jsonl').exists()
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    head = load_head(); initial = fingerprint(head); assert initial == plan['head_state_sha256']
    state = {k: v.numpy().astype(np.float64) for k, v in head.state_dict().items()}
    for name in ('head-checks', 'pipeline', 'oracle'):
        (HERE / name).mkdir()
    rows, stream, calls = [], {}, Counter()
    started = time.perf_counter(); model = None; failure = None; body_before = None
    ledger = (HERE / 'calls.jsonl').open('x')
    def register(kind, device, identity):
        calls[kind + '_' + device] += 1
        ledger.write(json.dumps({'kind': kind, 'device': device, 'id': identity, 'started_call': sum(calls.values())}) + '\n'); ledger.flush()
    try:
        with torch.inference_mode():
            causal_values = None; causal_expected = None
            for item in plan['snapshots']:
                path = Path(item['path']); identity = path.stem
                with np.load(path, allow_pickle=False) as saved:
                    index = geometry(len(saved['raw']))['vector_index']
                    values = c.pack_numpy(saved['audio'].copy(), index)
                expected = math.independent_head(values, state)
                output = {'features': values}
                for device in ('cpu', 'mps'):
                    head.to(device); register('head_only', device, identity)
                    actual = head(torch.from_numpy(values.copy()).to(device))
                    for task, tensor in actual.items():
                        observed = tensor.cpu().numpy().copy()
                        parity(observed, expected[task], absolute=.0001, relative=.0001)
                        output[device + '_' + task] = observed
                if causal_values is None and index == 25:
                    causal_values, causal_expected = values.copy(), {task: output['cpu_' + task] for task in ('action', 'pool')}
                file = HERE / 'head-checks' / (identity + '.npz'); npz(file, output)
                rows.append({'phase': 'head_math', 'id': identity, 'last_real_index': index, 'file': str(file), 'sha256': sha(file)})
            head.cpu()
            for cut in (7, 14):
                changed = causal_values.copy(); changed[:, ::2, cut:] *= np.float32(-1)
                changed[:, ::2, cut:] += np.float32(.5)
                register('head_only', 'cpu', f'causality-{cut}')
                output = {task: value.numpy().copy() for task, value in head(torch.from_numpy(changed)).items()}
                for task, actual in output.items():
                    np.testing.assert_array_equal(actual[:, :cut], causal_expected[task][:, :cut])
                    assert float(abs(actual[:, cut:] - causal_expected[task][:, cut:]).max()) > .0001
                file = HERE / 'head-checks' / f'causality-{cut}.npz'
                npz(file, {'features': changed, **output}); rows.append({'phase': 'causality', 'cut': cut, 'file': str(file), 'sha256': sha(file)})
            assert fingerprint(head) == initial
            model, body_before = load_audio(ASSETS)
            processor = AutoProcessor.from_pretrained(ASSETS, local_files_only=True)
            assert processor.feature_extractor.dither == 0
            for device in ('cpu', 'mps'):
                model.to(device); head.to(device)
                for job in plan['cpu_reference_jobs']:
                    raw = pcm(job['path'])[job['start']:job['end']]
                    register('pipeline', device, job['id'])
                    values, timing = pipeline(model, head, processor, raw, device)
                    with np.load(PREFIX / 'arrays' / (job['id'] + '-cpu.npz'), allow_pickle=False) as expected:
                        comparison = parity(values['features'][0].T, expected['audio'])
                    logits = math.independent_head(values['features'], state)
                    for task in logits:
                        parity(values['logits_' + task], logits[task], absolute=.0001)
                    file = HERE / 'pipeline' / f'{device}-{job["id"]}.npz'; npz(file, values)
                    rows.append({'phase': 'reference', 'device': device, 'id': job['id'], 'parity': comparison,
                        **timing, 'file': str(file), 'sha256': sha(file)})
            job = plan['cpu_reference_jobs'][0]; raw = pcm(job['path'])[job['start']:job['end']]
            for index in range(3):
                register('pipeline', 'mps', f'warmup-{index}')
                _, timing = pipeline(model, head, processor, raw, 'mps')
                rows.append({'phase': 'warmup', 'id': index, **timing})
            for job in plan['stream_jobs']:
                full = pcm(job['path']); assert len(full) == job['samples']
                trace = []; zero = time.perf_counter()
                for end in range(1280, len(full) // 1280 * 1280 + 1, 1280):
                    assert time.perf_counter() - started < plan['limits']['wall_seconds']
                    nominal = zero + end / 16000
                    remaining = nominal - time.perf_counter()
                    if remaining > 0:
                        time.sleep(remaining)
                    register('pipeline', 'mps', f'{job["id"]}-{end}')
                    values, timing = pipeline(model, head, processor, c.slice_pcm(full, end), 'mps')
                    available = timing['finish_clock'] - zero
                    file = HERE / 'pipeline' / f'{job["id"]}-{end}.npz'; npz(file, values)
                    row = {'id': job['id'], 'end': end, 'source_zero_clock': zero, 'nominal_arrival_clock': nominal,
                        'available_at': available, 'queue_seconds': max(0., timing['start_clock'] - nominal),
                        'cells': [{**cell, 'oldest_source_age': available - cell['cell_start'] / 16000,
                                   'center_age': available - (cell['cell_start'] + cell['cell_end']) / 32000} for cell in c.cells(end)],
                        **timing, 'file': str(file), 'sha256': sha(file)}
                    trace.append(row)
                stream[job['id']] = trace
                save(HERE / f'trace-{job["id"]}.json', trace)
                print({'source_job': job['id'], 'prefixes': len(trace), 'seconds': time.perf_counter() - started}, flush=True)
            model.cpu(); head.cpu()
            assert fingerprint(model) == body_before and fingerprint(head) == initial
            ledger.close()
            save(HERE / 'forward.json', {'records': rows, 'stream': stream, 'actual_calls': dict(calls),
                'body_state_sha256': body_before, 'head_state_sha256': initial, 'body_states_unchanged': 301,
                'head_states_unchanged': 32, 'optimizer_updates': 0, 'seconds': time.perf_counter() - started})
            counts = plan['planned_calls']
            assert dict(calls) == {k: counts[k] for k in ('head_only_cpu', 'head_only_mps', 'pipeline_cpu', 'pipeline_mps')}
            oracles = oracle(plan, stream)
            newest = [row['cells'][-1]['oldest_source_age'] for trace in stream.values() for row in trace]
            assert len(newest) == 267
            timed = oracles[1]
            checks = {'latest_bin_age_p95_within100ms': float(np.percentile(newest, 95)) <= .1,
                'timed_oracle_long_clean_at_least_three': timed['long_clean_effective'] >= 3,
                'oracle_keep_zero': timed['keep_intervals_attenuated'] == timed['source_keep_any_samples'] == 0,
                'oracle_unknown_zero': timed['unknown_any_samples'] == 0}
            save(HERE / 'execution.json', {'checks': checks, 'f0_screen_passed': all(checks.values()),
                'newest_bin_oldest_source_age_p50_p95_max': list(map(float, np.percentile(newest, (50, 95, 100)))),
                'source_prefixes': len(newest), 'actual_calls': dict(calls), 'body_states_unchanged': 301,
                'head_states_unchanged': 32, 'optimizer_updates': 0, 'trained': False,
                'quality_accepted': False, 'realtime_accepted': False, 'product_model_enabled': False,
                'protocol_sha256': sha(HERE / 'protocol.json'), 'seconds': time.perf_counter() - started})
            check()
            assert sum(p.stat().st_size for p in HERE.rglob('*') if p.is_file()) < plan['limits']['artifact_bytes']
            print({'F0_complete': True, 'checks': checks, 'calls': dict(calls), 'newest_age_p95': float(np.percentile(newest, 95)),
                'timed_oracle_long': timed['long_clean_effective'], 'quality_accepted': False}, flush=True)
    except Exception as error:
        failure = repr(error)
        if not ledger.closed:
            ledger.close()
        save(HERE / 'failure.json', {'error': failure, 'actual_calls_started': dict(calls), 'saved_records': rows,
            'source_jobs_completed': list(stream), 'optimizer_updates': 0, 'seconds': time.perf_counter() - started})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('phase', choices=('prepare', 'run'))
    {'prepare': prepare, 'run': run}[parser.parse_args().phase]()
