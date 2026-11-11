"""Freeze the data behind Build16, without moving or changing historical inputs."""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESEARCH = ROOT / 'build/research'
FIT = RESEARCH / 'meeting-primary-adaptation-v1'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class Snapshot:
    def __init__(self, output):
        self.output = output
        output.mkdir(parents=True, exist_ok=False)
        self.assets = {}
        self.origins = {}
        self.evidence = {}

    def save(self, relative, value):
        path = self.output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')

    def copy(self, source, category, expected=None):
        source = Path(source)
        if not source.is_absolute():
            source = ROOT / source
        origin = str(source.relative_to(ROOT))
        if origin in self.origins:
            result = self.origins[origin]
            if expected:
                assert self.assets[result]['sha256'] == expected, origin
            return result
        digest = sha(source)
        if expected:
            assert digest == expected, origin
        relative = f'{category}/{digest}{source.suffix.lower()}'
        if relative not in self.assets:
            target = self.output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            assert sha(target) == digest
            self.assets[relative] = {'sha256': digest, 'bytes': target.stat().st_size, 'original_paths': []}
        self.assets[relative]['original_paths'].append(origin)
        self.origins[origin] = relative
        return relative

    def preserve(self, source):
        source = Path(source)
        origin = str(source.relative_to(ROOT))
        if origin not in self.evidence:
            relative = 'evidence/' + origin
            target = self.output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            digest = sha(source)
            assert sha(target) == digest
            self.evidence[origin] = {'file': relative, 'sha256': digest, 'bytes': target.stat().st_size}
        return self.evidence[origin]['file']

    def job(self, source):
        row = deepcopy(source)
        if row.get('path'):
            row['audio'] = self.copy(row.pop('path'), 'audio', row['audio_sha256'])
        for interval in row.get('intervals', []):
            if interval.get('clip_path'):
                interval['audio'] = self.copy(interval.pop('clip_path'), 'audio', interval['audio_sha256'])
            # The full public recording is provenance, not a runtime dependency.
            if 'source_audio' in interval:
                interval['external_original_recording'] = interval.pop('source_audio')
        return row

    def pcm(self, path, fmt, digest, samples):
        path = Path(path)
        if fmt == 'quantized_PCM':
            with np.load(path, allow_pickle=False) as values:
                pcm = values['quantized_PCM']
                assert pcm.shape == (samples,) and str(pcm.dtype) == 'int32'
                assert hashlib.sha256(pcm.tobytes()).hexdigest() == digest
        else:
            assert fmt == 'analysis16_float32' and path.stat().st_size == samples * 4
            pcm = np.rint(np.fromfile(path, dtype='<f4') * np.float32(32768)).astype('<i4')
            assert hashlib.sha256(pcm.tobytes()).hexdigest() == digest
        return {'file': self.copy(path, 'inputs'), 'format': fmt, 'sample_rate': 16000,
                'samples': samples, 'quantized_int32_pcm_sha256': digest}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    assert shutil.disk_usage(args.output.parent if args.output.parent.exists() else ROOT).free > 1024**3
    snap = Snapshot(args.output.resolve())
    canonical_path = RESEARCH / 'raw10-action-preflight-v1/dataset.json'
    canonical = read(canonical_path)
    jobs = {str(row['id']): row for row in canonical['jobs']}
    snap.save('manifests/chinese-reviewed.json', {
        'schema': 'hearlo-data-view-v1', 'role': 'source_annotation_inventory_not_an_additional_split',
        'sample_rate': 16000, 'primary_records': canonical['primary_rows'],
        'contexts': [snap.job(row) for row in canonical['jobs']],
        'train_groups': canonical['train_groups'], 'development_groups': canonical['development_groups'],
        'original_evidence': snap.preserve(canonical_path),
        'qualification': 'Preserved single-primary research evidence; unknown remains -100; no quality upgrade.'})

    old_path = RESEARCH / 'qwen3-asr-new-primary-replay-v1/preparation.json'
    extra_path = old_path.with_name('new-primary-preparation.json')
    train = []
    for source in read(old_path)['rows']:
        row = {k: source[k] for k in ('id', 'kind', 'samples16')}
        row['input'] = snap.pcm(source['PCM_file'], source['PCM_format'], source['PCM_sha256'], source['samples16'])
        row['grid_labels'] = snap.copy(source['g0_file'], 'labels', source['g0_sha256'])
        if source['kind'] == 'original':
            row['source_context'] = snap.job(jobs[str(source['id'])])
        train.append(row)
    for source in read(extra_path)['rows']:
        row = {k: source[k] for k in ('id', 'kind', 'samples16', 'candidate_id', 'selected_samples', 'action',
                                     'speaker', 'source_sha256', 'source_samples', 'qualification', 'outside_reviewed_interval')}
        row['audio'] = snap.copy(source['audio'], 'audio', source['audio_sha256'])
        # Native captures exist for Dev/the meeting only. Preserve the source WAV
        # and the original G0 labels for these five old offline training contexts.
        row['grid_labels'] = snap.copy(source['g0_file'], 'labels', source['g0_sha256'])
        train.append(row)
    assert len(train) == 281
    snap.save('manifests/qwen-legacy-train.json', {
        'schema': 'hearlo-data-view-v1', 'role': 'train', 'contexts': train,
        'counts_by_kind': dict(Counter(row['kind'] for row in train)),
        'input_contract': '16kHz original immutable analysis PCM where provided; new_primary uses source WAV. G0 arrays retain original owners/action semantics.',
        'usage': 'Build15 training; Build16 retention uses 437 labeled feature blocks from these 281 contexts. Not 281 independent people or meetings.',
        'original_evidence': [snap.preserve(old_path), snap.preserve(extra_path)]})

    dev_path = RESEARCH / 'qwen3-asr-bounded-prefix-quality-v1/Dev-data.json'
    dev = []
    for source in read(dev_path)['rows']:
        meta = source['PCM_meta']
        dev.append({'id': source['id'], 'source_context': snap.job(source['job']),
                    'input': snap.pcm(meta['PCM_file'], 'quantized_PCM', meta['PCM_sha256'], source['job']['samples'])})
    assert len(dev) == 50
    snap.save('manifests/qwen-exposed-dev.json', {
        'schema': 'hearlo-data-view-v1', 'role': 'exposed_development_regression_not_blind_test',
        'contexts': dev, 'original_evidence': snap.preserve(dev_path),
        'limitation': '48 real contexts plus two synthetic zero controls. Repeatedly evaluated; not independent final acceptance and not used in the Build16 optimizer.'})

    labels = read(FIT / 'labels.json')
    review = read(FIT / 'review-snapshot.json')
    meeting_audio = ROOT / 'build/reports/meeting-model-rerun-build15-v1/original.wav'
    meeting = {'schema': 'hearlo-data-view-v1', 'source_id': 'EC32E540', 'role': 'adaptation_train_only',
               'audio': snap.copy(meeting_audio, 'audio', 'a0f4dda1eb7cfcb6479ff8f1869bf8ce8224fccd4662818489c62f5dcfe3871b'),
               'original_recording_package': snap.copy(ROOT / 'tmp/Hearlo-effect-sample-EC32E540.zip', 'recordings',
                   'b5061df59f229bfe480014f55567028489f225f7865c30dae25c4d4bc9d9c848'),
               'package_source_origin48': 8655360,
               'sample_rate': 48000, 'channels': 2, 'samples': 4670400,
               'source_supervision': labels['ranges'], 'known_seconds': labels['known_seconds'],
               'reviewed_parts': review['saved'], 'grid_labels': snap.copy(FIT / 'cells20ms.npz', 'labels'),
               'original_evidence': [snap.preserve(FIT / name) for name in ['review-snapshot.json', 'labels.json', 'label-audit.json']],
               'split_rule': 'Whole source used for training. Never split adjacent excerpts into independent test. Future meeting must be a new source.'}
    snap.save('manifests/meeting-ec32e540.json', meeting)
    for relative in ['build/reports/meeting-model-rerun-build15-v1/input-provenance.json',
                     'build/reports/meeting-model-rerun-build15-v1/cloud-audit/primary-feedback.json']:
        snap.preserve(ROOT / relative)

    # Retain the original review payloads as evidence, including unresolved and
    # fixture records. Their presence never makes them active training labels.
    for path in sorted((ROOT / 'build/review').rglob('*')):
        if path.is_file() and path.suffix.lower() in ('.json', '.csv', '.md', '.txt'):
            snap.preserve(path)
        elif path.is_file() and path.suffix.lower() == '.wav':
            snap.copy(path, 'audio')
    prefixes = ('joint-assisted-boundaries-', 'chinese-reviewed-', 'chinese-joint-', 'joint-feedback-import-',
                'neutral-filler-supervision-', 'phonetic-crosscheck-', 'new-speaker-location-',
                'alimeeting-topup-reviewed-', 'alimeeting-local-paired-topup-', 'alimeeting-new-speaker-pairs-',
                'chinese-action-confirmation-', 'chinese-semantic-contrast-', 'chinese-semantic-word-',
                'aishell1-normal-pilot-')
    for folder in sorted(RESEARCH.iterdir()):
        if folder.is_dir() and folder.name.startswith(prefixes):
            for path in sorted(folder.rglob('*')):
                if path.is_file() and path.suffix.lower() in ('.json', '.csv', '.md', '.txt'):
                    snap.preserve(path)
                elif path.is_file() and path.suffix.lower() == '.wav':
                    snap.copy(path, 'audio')
    for folder in [FIT, FIT / 'focused-replay', FIT / 'guarded', old_path.parent,
                   RESEARCH / 'qwen3-asr-sequence-teacher-g0-v1', RESEARCH / 'mfa-Train-prefix-v1',
                   ROOT / 'build/reports/meeting-adapted-build16-v1']:
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix.lower() in ('.json', '.md', '.py'):
                snap.preserve(path)

    historical = []
    for relative in ['.cache/acoustic/dataset.json', '.cache/acoustic-expanded-v5/dataset.json',
                     '.cache/acoustic-training-expansion-v1/dataset.json', '.cache/ami-training-expansion-v1/sidecars/dataset.json',
                     'build/research/qwen3-encoder-holdout-v1/dataset.json']:
        path = ROOT / relative
        if path.is_file():
            data = read(path)
            sessions = data.get('sessions', [])
            historical.append({'original_manifest': relative, 'evidence': snap.preserve(path),
                               'sessions': [{'session': r.get('session'), 'split': r.get('split'),
                                             'duration_seconds': r.get('duration_seconds')} for r in sessions],
                               'note': 'Historical English/AMI experiments; overlapping versions, not additive independent datasets. Original corpus audio indexed separately.'})
    for path in [ROOT / 'Tools/AcousticBaseline/sessions.json', ROOT / 'Tools/AcousticBaseline/README.md',
                 ROOT / 'Tools/DetectorReplay/resources.json', ROOT / 'Tools/DetectorReplay/alimeeting-resources.json',
                 ROOT / 'docs/v0.2/DATASET_RESEARCH_2026-10-19.md', ROOT / 'docs/v0.2/DATASET_SPEAKERS_AND_DIFFICULTY_2026-10-19.md']:
        if path.is_file():
            snap.preserve(path)
    snap.save('manifests/historical-datasets.json', {'role': 'historical_reference_not_current_training', 'versions': historical})

    external = []
    for folder in [ROOT / '.cache/baseline', ROOT / '.cache/ami-training-expansion-v1/audio',
                   ROOT / '.cache/baseline/alimeeting']:
        for path in sorted(folder.glob('*.wav')):
            external.append({'original_path': str(path.relative_to(ROOT)), 'resolved_path': str(path.resolve()),
                             'available': path.is_file(), 'bytes': path.stat().st_size if path.is_file() else None,
                             'kind': 'full_public_source_audio', 'content_rehashed_this_snapshot': False})
    for preparation in [read(old_path), read(extra_path)]:
        path = Path(preparation.get('file', preparation.get('source_feature_file')))
        external.append({'original_path': str(path.relative_to(ROOT)), 'resolved_path': str(path.resolve()),
                         'available': path.is_file(), 'kind': 'rebuildable_encoder_features',
                         'recorded_sha256': preparation.get('sha256', preparation.get('source_feature_sha256')),
                         'content_rehashed_this_snapshot': False})
    listed = {row['original_path'] for row in external}
    audio_by_sha = {value['sha256']: key for key, value in snap.assets.items() if key.startswith('audio/')}
    for job in canonical['jobs']:
        for interval in job.get('intervals', []):
            name = interval.get('source_audio')
            if not name or name in listed:
                continue
            path = ROOT / name
            external.append({'original_path': name, 'resolved_path': str(path.resolve()),
                             'available': path.is_file(), 'kind': 'original_public_source',
                             'recorded_sha256': interval['source_audio_sha256'],
                             'archived_copy': audio_by_sha.get(interval['source_audio_sha256']),
                             'content_rehashed_this_snapshot': False})
            listed.add(name)
    snap.save('external-resources.json', external)
    snap.save('asset-index.json', snap.assets)
    snap.save('evidence-index.json', snap.evidence)
    snap.save('catalog.json', {
        'schema': 'hearlo-dataset-snapshot-v1', 'snapshot': '2026-11-10-v1',
        'collections': {'annotation_inventory': 'manifests/chinese-reviewed.json',
                        'legacy_train': 'manifests/qwen-legacy-train.json',
                        'exposed_dev': 'manifests/qwen-exposed-dev.json',
                        'new_meeting': 'manifests/meeting-ec32e540.json',
                        'historical': 'manifests/historical-datasets.json'},
        'assets': 'asset-index.json', 'original_evidence': 'evidence-index.json',
        'external_resources': 'external-resources.json',
        'privacy': 'Includes private meeting audio; local archive only, not a public distribution.',
        'rules': ['No original files moved or changed.', 'No model weights or large feature caches copied.',
                  'Original evidence is immutable, may contain old absolute paths and obsolete flags; use collection manifests as portable entry points.',
                  'Evidence archives include unknown/fixture/superseded records, not automatically admissible labels.',
                  'No independent final test has been newly established.'],
        'counts': {'primary_records': 327, 'canonical_contexts': 307, 'legacy_train_contexts': 281,
                   'exposed_dev_contexts': 50, 'new_meeting_sources': 1,
                   'asset_files': len(snap.assets), 'evidence_files': len(snap.evidence),
                   'asset_bytes': sum(v['bytes'] for v in snap.assets.values()),
                   'evidence_bytes': sum(v['bytes'] for v in snap.evidence.values())}})
    manifests = ['catalog.json', 'asset-index.json', 'evidence-index.json', 'external-resources.json']
    manifests.extend(str(p.relative_to(snap.output)) for p in sorted((snap.output / 'manifests').glob('*.json')))
    snap.save('manifest-sha256.json', {name: sha(snap.output / name) for name in manifests})
    print(json.dumps(read(snap.output / 'catalog.json')['counts'], indent=2), flush=True)


if __name__ == '__main__':
    main()
