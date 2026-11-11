"""Validate a portable Hearlo data snapshot using only files inside the snapshot."""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import soundfile as sf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    root = args.snapshot.resolve()

    def path(relative):
        value = root / relative
        assert not Path(relative).is_absolute() and value.is_file(), relative
        assert value.resolve().is_relative_to(root) and not value.is_symlink(), relative
        return value

    def read(relative):
        return json.loads(path(relative).read_text())

    def sha(file):
        with file.open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest()

    for relative, digest in read('manifest-sha256.json').items():
        assert sha(path(relative)) == digest, 'Manifest changed: ' + relative
    catalog = read('catalog.json')
    assets = read(catalog['assets'])
    evidence = read(catalog['original_evidence'])
    for relative, record in assets.items():
        file = path(relative)
        assert file.stat().st_size == record['bytes'] and sha(file) == record['sha256'], relative
    for record in evidence.values():
        file = path(record['file'])
        assert file.stat().st_size == record['bytes'] and sha(file) == record['sha256'], record['file']

    def audio(relative, samples, rate, digest=None):
        assert relative in assets
        if digest:
            assert assets[relative]['sha256'] == digest
        info = sf.info(path(relative))
        assert info.frames == samples and info.samplerate == rate, relative

    def job(row):
        if row.get('synthetic_zero'):
            assert not row.get('audio')
            return
        audio(row['audio'], row['samples'], 16000, row['audio_sha256'])
        for interval in row['intervals']:
            assert interval['audio'] in assets
            assert assets[interval['audio']]['sha256'] == interval['audio_sha256']
        for key in ['source_action_spans', 'source_safe_spans', 'source_pool_spans']:
            for lo, hi, action in row.get(key, []):
                allowed = (-100, 0, 1, 2) if key == 'source_pool_spans' else (-100, 0, 1)
                assert 0 <= lo < hi <= row['samples'] and action in allowed

    def pcm(row):
        file = path(row['file'])
        assert row['file'] in assets
        if row['format'] == 'quantized_PCM':
            with np.load(file, allow_pickle=False) as z:
                values = z['quantized_PCM'].astype('<i4')
        else:
            assert row['format'] == 'analysis16_float32'
            values = np.rint(np.fromfile(file, dtype='<f4') * np.float32(32768)).astype('<i4')
        assert values.shape == (row['samples'],)
        assert hashlib.sha256(values.tobytes()).hexdigest() == row['quantized_int32_pcm_sha256']

    canonical = read(catalog['collections']['annotation_inventory'])
    original = read(canonical['original_evidence'])
    assert canonical['primary_records'] == original['primary_rows']
    assert len(canonical['contexts']) == 307 and len(canonical['primary_records']) == 327
    assert Counter(r['role'] for r in canonical['primary_records']) == {'train_candidate': 277, 'development_candidate': 50}
    assert Counter(r['default_action'] for r in canonical['primary_records']) == {1: 147, 0: 175, -100: 5}
    assert not set(canonical['train_groups']) & set(canonical['development_groups'])
    originals = {str(row['id']): row for row in original['jobs']}
    for row in canonical['contexts']:
        job(row)
        for key in ('source_action_spans', 'source_safe_spans', 'source_pool_spans', 'role', 'origin'):
            assert row.get(key) == originals[str(row['id'])].get(key)
    train_sources = {r['source_sha256'] for r in canonical['contexts'] if r['role'] == 'train_candidate'}
    dev_sources = {r['source_sha256'] for r in canonical['contexts'] if r['role'] == 'development_candidate'}
    assert not train_sources & dev_sources

    training = read(catalog['collections']['legacy_train'])
    assert len(training['contexts']) == 281
    assert Counter(r['kind'] for r in training['contexts']) == {'original': 258, 'supplement': 14, 'history': 4, 'new_primary': 5}
    extra_positive_cells = 0
    for row in training['contexts']:
        if 'input' in row:
            pcm(row['input'])
        else:
            assert row['kind'] == 'new_primary'
            audio(row['audio'], row['samples16'], 16000)
            assert row['source_sha256'] not in dev_sources
        if 'source_context' in row:
            job(row['source_context'])
            assert row['source_context']['role'] in ('train_candidate', 'train_calibration')
        with np.load(path(row['grid_labels']), allow_pickle=False) as z:
            action = z['action']
            assert len(action) == row['samples16'] // 320
            assert set(np.unique(action)) <= {-100, 0, 1}
            assert z['owners'].shape == (len(action), 3)
            if row['kind'] == 'new_primary':
                assert not (action == 0).any()
                extra_positive_cells += int((action == 1).sum())
    assert extra_positive_cells == 69

    development = read(catalog['collections']['exposed_dev'])
    assert len(development['contexts']) == 50
    assert sum(bool(r['source_context'].get('synthetic_zero')) for r in development['contexts']) == 2
    for row in development['contexts']:
        job(row['source_context'])
        pcm(row['input'])
        assert row['source_context'].get('synthetic_zero') or row['source_context']['role'] == 'development_candidate'

    meeting = read(catalog['collections']['new_meeting'])
    audio(meeting['audio'], 4670400, 48000)
    assert sf.info(path(meeting['audio'])).channels == 2 and meeting['role'] == 'adaptation_train_only'
    original_pcm, _ = sf.read(path(meeting['audio']), dtype='float32', always_2d=True)
    with zipfile.ZipFile(path(meeting['original_recording_package'])) as bundle:
        prefix = 'Hearlo-effect-sample/'
        session = json.loads(bundle.read(prefix + 'session.json'))
        offset = 0
        for segment in session['segments']:
            directory = prefix + segment['directory'] + '/'
            info = json.loads(bundle.read(directory + 'manifest.json'))
            raw = bundle.read(directory + 'original.wav')
            assert hashlib.sha256(raw).hexdigest() == info['sha256']['original.wav']
            pcm_part, rate = sf.read(io.BytesIO(raw), dtype='float32', always_2d=True)
            assert rate == 48000 and info['source_start'] == meeting['package_source_origin48'] + offset
            np.testing.assert_array_equal(pcm_part, original_pcm[offset:offset + len(pcm_part)])
            offset += len(pcm_part)
        assert offset == len(original_pcm)
    labels = np.full(4670400, -2, np.int8)
    codes = {'weaken': 1, 'keep': 0, 'unknown': -100}
    previous = 0
    for row in meeting['source_supervision']:
        assert row['start'] == previous and row['end'] > previous
        labels[row['start']:row['end']] = codes[row['label']]
        previous = row['end']
    assert previous == len(labels)
    assert {key: float((labels == value).sum() / 48000) for key, value in codes.items()} == meeting['known_seconds']
    assert len(meeting['reviewed_parts']) == 10
    counts = Counter(a['label'] for part in meeting['reviewed_parts'].values() for a in part['annotations'])
    assert counts == {'weaken': 16, 'keep': 6, 'unknown': 15}
    with np.load(path(meeting['grid_labels']), allow_pickle=False) as z:
        assert Counter(z['action']) == {1: 324, 0: 4322, -100: 219}

    result = {'passed': True, 'snapshot_only_validation': True, 'original_workspace_reads': 0,
              'manifest_checksums_verified': True,
              'asset_files_verified': len(assets), 'evidence_files_verified': len(evidence),
              'primary_records': 327, 'train_contexts': 281, 'development_contexts': 50,
              'meeting_annotations': dict(counts), 'original_labels_preserved': True,
              'canonical_source_split_disjoint': True, 'independent_blind_test_created': False,
              'original_meeting_zip_pcm_and_source_clock_verified': True,
              'external_public_libraries_and_encoder_caches_required_for_core_validation': False,
              'indexed_bytes': sum(r['bytes'] for r in assets.values()) + sum(r['bytes'] for r in evidence.values())}
    if args.report:
        with args.report.open('x') as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
