"""Bind reviewed old/new supervision to immutable native-prefix inputs."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT / 'datasets/2026-11-10-v1'
VIEW = ROOT / 'datasets/2026-11-10-single-head-v1'
EXTERNAL = Path('/Volumes/Inbox/Hearlo/experiments/qwen-single-head-joint-prefix-v1')
LEGACY = ROOT / 'build/research/qwen3-asr-bounded-prefix-quality-v1'
CAPTURE = ROOT / 'build/research/meeting-primary-adaptation-v1'


def read(path): return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def cells_for(spans, samples):
    # Current public source clock: analysis16 k maps to source16 k-32.
    dense = np.full(samples, -100, np.int8)
    for lo, hi, action in spans:
        if action == 1:
            dense[lo:hi] = 1
    for lo, hi, action in spans:
        if action == 0:
            dense[lo:hi] = 0
    result = np.full(samples // 320, -100, np.int64)
    for k in range(len(result)):
        lo, hi = max(0, k * 320 - 32), (k + 1) * 320 - 32
        if (dense[lo:hi] == 0).any():
            result[k] = 0
        elif (dense[lo:hi] == 1).all():
            result[k] = 1
    # Independent interval test, not the same dense implementation.
    for k, value in enumerate(result):
        lo, hi = max(0, k * 320 - 32), (k + 1) * 320 - 32
        expected = -100
        if any(action == 0 and max(lo, a) < min(hi, b) for a, b, action in spans):
            expected = 0
        else:
            end = lo
            for a, b, action in sorted(spans):
                if action == 1 and a <= end < b:
                    end = max(end, b)
            if end >= hi:
                expected = 1
        assert value == expected, (k, value, expected)
    return result


def main():
    VIEW.mkdir(exist_ok=False)
    EXTERNAL.mkdir(exist_ok=False)
    (EXTERNAL / 'pcm').mkdir()
    (VIEW / 'labels').mkdir()
    assets = read(BASE / 'asset-index.json')
    for name, digest in read(BASE / 'manifest-sha256.json').items():
        assert sha(BASE / name) == digest
    portable = read(BASE / 'manifests/qwen-legacy-train.json')['contexts']
    old_rows = {str(row['id']): row for row in read(LEGACY / 'Train-data.json')['rows']}
    old_scores = {str(row['id']): row for row in read(LEGACY / 'Train-result.json')['rows']}
    source_hashes = {}
    jobs, audit, manifest = [], [], []
    for item in portable:
        key = str(item['id'])
        old = old_rows[key]
        assert old['kind'] == item['kind'] and old['job']['samples'] == item['samples16']
        if item.get('input'):
            meta = item['input']
            path = BASE / meta['file']
            assert sha(path) == assets[meta['file']]['sha256']
            if meta['format'] == 'quantized_PCM':
                with np.load(path, allow_pickle=False) as z: pcm = z['quantized_PCM'].astype('<i4')
            else:
                pcm = np.rint(np.fromfile(path, '<f4') * np.float32(32768)).astype('<i4')
        else:
            # Five added primary contexts have their source WAV in the snapshot;
            # preserve their already-verified quantized input as an explicit delta.
            path = Path(old['PCM_meta']['PCM_file'])
            with np.load(path, allow_pickle=False) as z: pcm = z['quantized_PCM'].astype('<i4')
            audio = BASE / item['audio']
            assert sha(audio) == assets[item['audio']]['sha256']
            np.save(VIEW / 'labels' / (key + '-quantized-input.npy'), pcm)
        pcm_sha = hashlib.sha256(pcm.tobytes()).hexdigest()
        assert pcm_sha == old['PCM_meta']['PCM_sha256'] and len(pcm) == item['samples16']
        source_hashes[str(path.relative_to(ROOT))] = sha(path)
        out = EXTERNAL / 'pcm' / (key + '.f32')
        (pcm.astype(np.float32) / np.float32(32768)).astype('<f4').tofile(out)
        job = old['job']
        if item.get('source_context'):
            assert job.get('source_action_spans') == item['source_context'].get('source_action_spans')
            assert job.get('role') in ('train_candidate', 'train_calibration')
        spans = job.get('source_action_spans', job['source_safe_spans'])
        action = cells_for(spans, len(pcm))
        label_file = VIEW / 'labels' / (key + '.npz')
        np.savez_compressed(label_file, action=action)
        jobs.append({'id': key, 'kind': item['kind'], 'job': job, 'input': str(out), 'input_sha256': sha(out),
                     'labels': str(label_file.relative_to(VIEW)), 'labels_sha256': sha(label_file),
                     'samples16': len(pcm), 'cache': str(EXTERNAL / 'native' / ('train-' + key)),
                     'quantized_PCM_sha256': pcm_sha})
        score = old_scores[key]['score']
        for target in score.get('targets', []):
            if not target['effective']:
                audit.append({'context': key, 'kind': item['kind'], **target,
                              'status': 'existing_primary_positive_needs_native_baseline_confirmation'})
        manifest.append(f'train-{key}\tanalysis16\t{out}\n')
    assert len(jobs) == 281
    save(VIEW / 'manifest.json', {'schema': 'hearlo-single-head-joint-data-v1',
         'base_snapshot': '../2026-11-10-v1', 'base_manifest_sha256': sha(BASE / 'manifest-sha256.json'),
         'train': jobs, 'meeting': {'manifest': '../2026-11-10-v1/manifests/meeting-ec32e540.json',
             'manifest_sha256': sha(BASE / 'manifests/meeting-ec32e540.json'), 'cache': str(CAPTURE / 'native/meeting')},
         'development': {'manifest': '../2026-11-10-v1/manifests/qwen-exposed-dev.json',
             'manifest_sha256': sha(BASE / 'manifests/qwen-exposed-dev.json'), 'used_for_training': False},
         'new_human_labels': 0, 'unknown_relabelled': False,
         'old_replay_change': 'Old reviewed action labels on actual native prefixes enter supervised loss, instead of only matching the old head on full-block features.',
         'source_files_sha256': source_hashes})
    (HERE / 'train.tsv').write_text(''.join(manifest))
    save(HERE / 'data-preparation.json', {'passed': True, 'train_contexts': len(jobs),
         'train_seconds': sum(row['samples16'] for row in jobs) / 16000,
         'kinds': dict(Counter(row['kind'] for row in jobs)), 'prior_unsatisfied_targets': audit,
         'prior_score_contract': 'Historical finite-prefix ideal-time/gentle coverage; not yet the current native immutable-PCM baseline.',
         'labels_independently_checked': True, 'development_used': False, 'new_training_updates': 0,
         'dataset_manifest_sha256': sha(VIEW / 'manifest.json'), 'external_output': str(EXTERNAL),
         'local_feature_bytes_created': 0})
    for name, digest in read(CAPTURE / 'capture-build.json')['source_sha256'].items():
        assert sha(ROOT / name) == digest
    save(HERE / 'capture-protocol.json', {'model': 'build/models/qwen-metal-trial-v1',
         'capture_binary_sha256': sha(CAPTURE / 'capture'), 'manifest_sha256': sha(HERE / 'train.tsv'),
         'data_sha256': sha(VIEW / 'manifest.json'), 'purpose': 'All 281 Train contexts, actual native product prefixes, baseline decisions and supervised features; not a new quality trial.',
         'source_buffer_ms': 100, 'new_model_training': False, 'hardware_audio': False,
         'output': str(EXTERNAL / 'native'), 'maximum_runtime_seconds': 7200,
         'resume_rule': 'Never restart on observation timeout. Inspect live handle and completed per-context files; preserve interrupted outputs.'})
    print('Prepared', len(jobs), 'Train contexts; known historical weak targets:', len(audit), flush=True)


if __name__ == '__main__': main()
