"""Freeze actual saved labels and score the existing native run; no training."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REVIEW = ROOT / 'build/review/meeting-training-annotation-v1'
RUN = ROOT / 'build/reports/meeting-model-rerun-build15-v1'
sys.path.insert(0, str(ROOT / 'Tools/DetectorReplay'))
from meeting_review import saved_state, supervision


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(name, value):
    with (HERE / name).open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def main():
    package = read(REVIEW / 'package.json')
    canonical = {k: v for k, v in package.items() if k != 'package_sha256'}
    assert hashlib.sha256(json.dumps(canonical, sort_keys=True, ensure_ascii=False).encode()).hexdigest() == package['package_sha256']
    assert sha(REVIEW / package['audio_file']) == package['audio_sha256']
    for name in ('original_source', 'primary_feedback'):
        assert sha(ROOT / package[name + '_path']) == package[name + '_sha256']
    state = saved_state(REVIEW / 'feedback', package)
    assert set(state) == {s['id'] for s in package['segments']}
    assert all(s['coverage'] == 'complete' and s['listened'] for s in state.values())
    labels = supervision(package, state)
    rate, count = package['source_rate'], package['source_frames']
    assert rate == 48000 and count == 4670400
    action = {'unknown': -100, 'keep': 0, 'weaken': 1}
    dense = np.full(count, -100, np.int8)
    cursor = 0
    for row in labels['ranges']:
        assert row['start'] == cursor and row['end'] > cursor
        dense[row['start']:row['end']] = action[row['label']]
        cursor = row['end']
    assert cursor == count

    # Independent reconstruction verifies masks without reusing the sweep implementation.
    expected = np.full(count, -100, np.int8)
    annotations, changes = [], []
    for segment in package['segments']:
        a, b = segment['start'], segment['end']
        row = state[segment['id']]
        expected[a:b] = 0
        original = {x['id']: x for x in segment['annotations']}
        for item in row['annotations']:
            expected[item['start']:item['end']] = action[item['label']]
            annotations.append({**item, 'part': segment['id']})
            old = original.get(item['id'])
            diff = {k: [old.get(k), item.get(k)] for k in ('start', 'end', 'label') if old and old.get(k) != item.get(k)}
            if diff:
                changes.append({'id': item['id'], 'part': segment['id'], 'changes': diff})
        for item in row['annotations']:
            for edge in ('start', 'end'):
                expected[max(a, item[edge] - 960):min(b, item[edge] + 960)] = -100
    np.testing.assert_array_equal(dense, expected)
    assert labels['all_segments_checked']

    comparison = read(RUN / 'cadence20/comparison.json')
    for name in ('gain48.f32', 'inference.json'):
        assert sha(RUN / 'cadence20' / name) == comparison['artifacts_sha256'][name]
    assert sha(RUN / 'cadence20/original.wav') == comparison['artifacts_sha256']['original.wav']
    inference = read(RUN / 'cadence20/inference.json')
    requests = [x for x in inference['model_events'] if x['kind'] == 'request']
    assert len(requests) == inference['requests'] == 4865
    starts, ends = [], []
    for k, row in enumerate(requests):
        assert row['mapped'] and row['analysis_start'] == k * 320 and row['analysis_end'] == (k + 1) * 320
        assert row['source_start'] == max(0, k * 960 - 96)
        assert row['source_end'] == (k + 1) * 960 - 96
        starts.append(row['source_start'])
        ends.append(row['source_end'])
    cells = np.full(len(requests), -100, np.int64)
    for k, (a, b) in enumerate(zip(starts, ends)):
        if np.all(dense[a:b] == dense[a]):
            cells[k] = dense[a]

    prediction = np.zeros(count, bool)
    intervals = []
    for row in comparison['new_intervals']:
        a, b = round(row['start_sec'] * rate), round(row['end_sec'] * rate)
        assert 0 <= a < b <= count
        prediction[a:b] = True
        intervals.append((a, b))
    gain = np.fromfile(RUN / 'cadence20/gain48.f32', dtype='<f4')
    assert len(gain) == count and np.isfinite(gain).all() and np.all((gain > 0) & (gain <= 1))
    audio, sample_rate = sf.read(RUN / 'original.wav', dtype='float32', always_2d=True)
    assert audio.shape == (count, 2) and sample_rate == rate
    run_audio, run_rate = sf.read(RUN / 'cadence20/original.wav', dtype='float32', always_2d=True)
    assert run_rate == rate
    np.testing.assert_array_equal(audio, run_audio)
    energy = np.sum(audio.astype(np.float64) ** 2, axis=1)
    deep = gain <= 10 ** (-6 / 20)

    def measures(a, b):
        raw_energy = energy[a:b].sum()
        return {'prediction_fraction': float(prediction[a:b].mean()),
                'actual_at_least_6db_fraction': float(deep[a:b].mean()),
                'actual_energy_change_db': float(10 * np.log10(np.dot(energy[a:b], gain[a:b].astype(float) ** 2) / raw_energy)) if raw_energy > 0 else None}

    scored = [{**x, 'start_sec': x['start'] / rate, 'end_sec': x['end'] / rate,
               **measures(x['start'], x['end'])} for x in annotations]
    by_label = {}
    for label, code in action.items():
        mask = dense == code
        overlap = int((mask & prediction).sum())
        # Verify sample overlap against integer interval intersection arithmetic.
        independent = sum(max(0, min(b, r['end']) - max(a, r['start']))
                          for a, b in intervals for r in labels['ranges'] if r['label'] == label)
        assert overlap == independent
        by_label[label] = {'reviewed_seconds_after_boundary_guard': float(mask.sum() / rate),
                           'prediction_seconds': overlap / rate,
                           'actual_at_least_6db_seconds': float((mask & deep).sum() / rate),
                           'actual_any_attenuation_seconds': float((mask & (gain < 1 - 1e-6)).sum() / rate)}

    paths = [REVIEW / 'package.json', REVIEW / package['audio_file'],
             ROOT / package['original_source_path'], ROOT / package['primary_feedback_path'],
             ROOT / 'Tools/DetectorReplay/meeting_review.py', Path(__file__),
             RUN / 'cadence20/comparison.json', RUN / 'cadence20/inference.json', RUN / 'cadence20/gain48.f32', RUN / 'cadence20/original.wav']
    paths += sorted((REVIEW / 'feedback').glob('meeting-*.json'))
    feedback = {str(p.relative_to(ROOT)): sha(p) for p in paths if p.parent == REVIEW / 'feedback'}
    save('labels.json', labels)
    save('review-snapshot.json', {'package_sha256': package['package_sha256'], 'saved': state, 'feedback_sha256': feedback})
    with (HERE / 'cells20ms.npz').open('xb') as stream:
        np.savez_compressed(stream, source_start=np.array(starts), source_end=np.array(ends), action=cells)
    save('label-audit.json', {'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in paths},
         'all_segments_complete': True, 'duration_seconds': count / rate,
         'annotation_counts': dict(Counter(x['label'] for x in annotations)),
         'boundary_adjusted_ranges': sum(any(k in x['changes'] for k in ('start', 'end')) for x in changes),
         'label_changes': sum('label' in x['changes'] for x in changes), 'changes': changes,
         'supervision_seconds': labels['known_seconds'], 'dense_mask_independent_verified': True,
         'mapped_cells': len(cells), 'cell_counts': dict(Counter(str(int(x)) for x in cells)),
         'cell_rule': 'Whole 20ms product source-mapped cell must have one known label; mixed or unknown -> IGNORE.',
         'clock_verified_against_all_native_requests': True,
         'final_source_tail_ignored_samples': count - ends[-1],
         'research_supervision_admitted': True, 'formal_boundary_accuracy_verified': False,
         'crosscheck_verified': False, 'independent_blind_evaluation': False,
         'training_started': False, 'product_changed': False})
    save('baseline.json', {'source': 'Existing Build15 cadence20 full native replay; no new inference this step.',
         'annotation_condition': 'Single-primary assisted whole-recording review. Suggested intervals visible; not blind recall evaluation.',
         'by_label': by_label, 'annotations': scored,
         'target_intervals': sum(x['label'] == 'weaken' for x in scored),
         'targets_any_prediction': sum(x['label'] == 'weaken' and x['prediction_fraction'] > 0 for x in scored),
         'targets_at_least_half_6db': sum(x['label'] == 'weaken' and x['actual_at_least_6db_fraction'] >= .5 for x in scored),
         'explicit_keep_intervals': sum(x['label'] == 'keep' for x in scored),
         'explicit_keep_with_prediction': sum(x['label'] == 'keep' and x['prediction_fraction'] > 0 for x in scored),
         'unknown_not_scored_as_correct_or_wrong': True,
         'temporal_metrics_are_not_word_accuracy': True, 'no_new_human_damage_judgment': True,
         'physical_latency_measured': False, 'quality_accepted': False})
    print(json.dumps({'all_segments_complete': True, 'counts': dict(Counter(x['label'] for x in annotations)),
                      'supervision_seconds': labels['known_seconds'], 'mapped_cells': dict(Counter(str(int(x)) for x in cells))}, ensure_ascii=False))


if __name__ == '__main__':
    main()
