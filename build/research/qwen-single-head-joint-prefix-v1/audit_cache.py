"""Check native prefixes and identify reviewed false-negative/false-positive supervision."""
import argparse
import json
import re
import numpy as np
import torch
import common as c


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    data = c.read(c.VIEW / 'manifest.json')
    if not args.preflight:
        completed = c.read(c.HERE / 'capture-completion.json')
        assert completed['exit_code'] == 0
    torch.set_num_threads(1)
    head = c.engine.model()
    reports = []
    logged = {key: (int(calls), int(commands), int(size)) for key, calls, commands, size in re.findall(
        r'^train-(\S+) queries=(\d+) commands=(\d+) feature_bytes=(\d+)',
        (c.HERE / 'capture.log').read_text(), re.MULTILINE)}
    contexts = data['train'][:3] if args.preflight else data['train']
    for row in contexts:
        cache = c.engine.Cache(row['cache'])
        assert c.sha(cache.path / 'analysis16.f32') == row['input_sha256']
        assert c.sha(c.VIEW / row['labels']) == row['labels_sha256']
        cells = np.load(c.VIEW / row['labels'])['action']
        labels = cache.labels(cells)
        old = cache.rows[:, 9:].reshape(-1, 3, 2)
        commands = int((c.engine.probabilities(old) >= c.THRESHOLD).sum())
        assert logged[row['id']] == (len(cache.calls), commands, (cache.path / 'features.f32').stat().st_size)
        assert np.array_equal(cache.rows[:, 5], np.arange(2, int(cache.rows[-1, 5]) + 1))
        assert np.all(cache.rows[:, 1] <= (row['samples16'] // 320) * 320)
        assert np.all(cache.rows[:, 5] < row['samples16'] // 320)
        current = cache.evaluate(head)
        delta = float(np.max(np.abs(old-current)))
        assert delta < 1e-3, (row['id'], delta)
        assert np.array_equal(c.engine.probabilities(old) >= c.THRESHOLD,
                              c.engine.probabilities(current) >= c.THRESHOLD), row['id']
        assert cache.width <= 30 and len(cells) == row['samples16'] // 320
        score = c.mask_stats(row['job'], c.engine.prediction(cache, old, row['samples16'] * 3))
        known = (labels != -100).any(axis=1)
        reports.append({'id': row['id'], 'kind': row['kind'], 'calls': len(cache.calls), 'candidate_rows': len(cache.rows),
                        'baseline_commands': commands,
                        'score': score, 'supervised_calls': int(known.sum()),
                        'positive_calls': int((labels == 1).any(axis=1).sum()),
                        'negative_calls': int((labels == 0).any(axis=1).sum()),
                        'native_torch_max_logit_error': delta,
                        'query_sha256': c.sha(cache.path / 'queries.csv'),
                        'features_sha256': c.sha(cache.path / 'features.f32')})
        print(row['id'], 'calls', len(cache.calls), 'supervised', int(known.sum()), 'delta', delta, flush=True)
    targets = [(row['id'], t) for row in reports for t in row['score']['targets']]
    value = {'passed': True, 'preflight_only': args.preflight, 'contexts': len(reports), 'rows': reports,
             'positive_targets': len(targets), 'covered_half': sum(t['covered_half'] for _, t in targets),
             'uncovered_targets': [{'context': key, **target} for key, target in targets if not target['covered_half']],
             'true_keep_prediction_ms_context_sum': sum(r['score']['true_keep_predicted_samples'] for r in reports) / 48,
             'policy_keep_prediction_ms_context_sum': sum(r['score']['policy_keep_predicted_samples'] for r in reports) / 48,
             'dev_used': False, 'dataset_manifest_sha256': c.sha(c.VIEW / 'manifest.json'),
             'source_clock': 'analysis16 * 3 - 96, once; exact supplied immutable input',
             'human_labels_added': 0, 'training_updates': 0}
    c.save('cache-preflight.json' if args.preflight else 'native-train-baseline.json', value)


if __name__ == '__main__': main()
