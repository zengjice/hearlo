"""Six bounded diagnostic forwards; extra fences identify stages, not timing admission."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from pathlib import Path
import argparse
import json
import time
import numpy as np
import torch
from transformers import AutoProcessor
import probe as p
from tail_model import pack
import contract as c


def freeze():
    assert p.read(p.HERE / 'verification.json')['passed']
    assert p.read(p.HERE / 'execution.json')['f0_screen_passed'] is False
    plan = p.read(p.HERE / 'protocol.json'); job = plan['stream_jobs'][0]
    assert job['id'] == 'p006'
    cases = [{'end': end, 'prior_record': next(r for r in p.read(p.HERE / 'forward.json')['stream'][job['id']] if r['end'] == end)}
             for end in (1280, 16640, 32000)]
    files = [Path(__file__), p.HERE / 'protocol.json', p.HERE / 'forward.json', p.HERE / 'verification.json',
             p.HERE / 'head-random.pt', p.HERE / 'cost-attribution.json', p.HERE / 'queue-counterfactual.json']
    files += [Path(row['prior_record']['file']) for row in cases]
    p.save(p.HERE / 'profile-protocol.json', {'source_sha256': {str(file): p.sha(file) for file in files},
        'job': job, 'cases': cases, 'warmups': 3, 'model_calls': 6,
        'scope': 'Post-failure diagnosis only. Sameaudio301states/randomhead32states,FP32SDPA/MPS,originalinput/processor. Three2swarmups+exact0.08/1.04/2sprefixesofp006;newCPUmodelcalls0. ExplicitMPSfencesafterinputtransfer/body/head isolate stages butperturb timing,so no percentiles/admission/quality andno replacementoforiginal267sourceclocks.',
        'limits': {'wall_seconds': 60, 'artifact_bytes': 4 * 2**20},
        'optimizer_updates': 0, 'quality_accepted': False})


def run():
    plan = p.read(p.HERE / 'profile-protocol.json'); p.check()
    for file, expected in plan['source_sha256'].items():
        assert p.sha(file) == expected, file
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    assert os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') in (None, '0')
    body, before = p.load_audio(p.ASSETS); head = p.load_head(); head_before = p.fingerprint(head)
    body.to('mps'); head.to('mps')
    processor = AutoProcessor.from_pretrained(p.ASSETS, local_files_only=True)
    raw = p.pcm(plan['job']['path']); count = 0; rows = []; started = time.perf_counter()
    with (p.HERE / 'profile-calls.jsonl').open('x') as ledger, torch.inference_mode():
        for index in range(3):
            count += 1; ledger.write(json.dumps({'call': count, 'phase': 'warmup'}) + '\n'); ledger.flush()
            p.pipeline(body, head, processor, c.slice_pcm(raw, 32000), 'mps')
        for case in plan['cases']:
            assert time.perf_counter() - started < plan['limits']['wall_seconds']
            segment = c.slice_pcm(raw, case['end'])
            count += 1; ledger.write(json.dumps({'call': count, 'phase': 'profile', 'end': case['end']}) + '\n'); ledger.flush()
            torch.mps.synchronize(); t0 = time.perf_counter()
            grid = p.geometry(len(segment))
            inputs = processor.apply_transcription_request(audio=segment.astype(np.float32) / 32768, prompt=p.PROMPT, return_tensors='pt')
            device_inputs = {k: v.to('mps') for k, v in inputs.items()}
            torch.mps.synchronize(); t1 = time.perf_counter()
            sequence = body(device_inputs)
            torch.mps.synchronize(); t2 = time.perf_counter()
            features = pack(sequence, grid['vector_index']); logits = head(features)
            torch.mps.synchronize(); t3 = time.perf_counter()
            arrays = {'features': features.cpu().numpy().copy()}
            for task, values in logits.items():
                arrays['logits_' + task] = values.cpu().numpy().copy()
                arrays['prob_' + task] = values.softmax(-1).cpu().numpy().copy()
            torch.mps.synchronize(); t4 = time.perf_counter()
            previous = case['prior_record']; comparisons = {}
            with np.load(previous['file'], allow_pickle=False) as saved:
                for name, values in arrays.items():
                    comparisons[name] = p.parity(values, saved[name])
            file = p.HERE / f'profile-{case["end"]}.npz'; p.npz(file, arrays)
            rows.append({'end': case['end'], 'inputs': {k: {'shape': list(v.shape), 'sha256': p.digest(v.numpy())} for k, v in inputs.items()},
                'preprocess_transfer_ms': (t1 - t0) * 1000, 'audio_encoder_ms': (t2 - t1) * 1000,
                'pack_head_ms': (t3 - t2) * 1000, 'readout_diagnostic_copy_ms': (t4 - t3) * 1000,
                'profile_total_ms': (t4 - t0) * 1000, 'original_compute_ms': previous['compute_seconds'] * 1000,
                'parity_to_original': comparisons, 'file': str(file), 'sha256': p.sha(file)})
    body.cpu(); head.cpu()
    assert count == 6 and p.fingerprint(body) == before and p.fingerprint(head) == head_before
    for file, expected in plan['source_sha256'].items():
        assert p.sha(file) == expected, file
    result = {'diagnostic_complete': True, 'cases': rows, 'actual_model_calls': count, 'body_states_unchanged': 301,
        'head_states_unchanged': 32, 'optimizer_updates': 0, 'changes_original_f0_verdict': False, 'quality_accepted': False,
        'source_sha256': {str(p.HERE / name): p.sha(p.HERE / name) for name in ('profile_cost.py', 'profile-protocol.json', 'profile-calls.jsonl')}}
    p.save(p.HERE / 'profile.json', result)
    print({'profile_complete': True, 'calls': count, 'cases': [{k: row[k] for k in ('end', 'preprocess_transfer_ms', 'audio_encoder_ms', 'pack_head_ms', 'readout_diagnostic_copy_ms')} for row in rows]}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('phase', choices=('freeze', 'run'))
    globals()[parser.parse_args().phase]()
