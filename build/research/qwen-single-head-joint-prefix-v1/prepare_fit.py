"""Compact only genuinely supervised native-prefix calls; freeze one joint fit."""
import math
from pathlib import Path
import numpy as np
import torch
import common as c


def main():
    baseline = c.read(c.HERE / 'native-train-baseline.json')
    assert baseline['passed'] and not baseline['preflight_only'] and baseline['contexts'] == 281
    data = c.read(c.VIEW / 'manifest.json')
    assert c.sha(c.VIEW / 'manifest.json') == baseline['dataset_manifest_sha256']
    specs = [{'id': row['id'], 'domain': 'old', 'path': row['cache'],
              'cells': str(c.VIEW / row['labels'])} for row in data['train']]
    frozen = c.ROOT / 'datasets/2026-11-10-v1'
    meeting = c.read(frozen / 'manifests/meeting-ec32e540.json')
    verification = c.read(c.PREVIOUS / 'native-prefix-verification.json')
    assert verification['passed']
    for relative, digest in verification['sources'].items():
        assert c.sha(c.ROOT / relative) == digest, relative
    assert c.sha(frozen / meeting['grid_labels']) == c.sha(c.PREVIOUS / 'cells20ms.npz')
    specs.append({'id': 'meeting', 'domain': 'meeting', 'path': str(c.PREVIOUS / 'native/meeting'),
                  'cells': str(frozen / meeting['grid_labels'])})
    total = sum(row['supervised_calls'] for row in baseline['rows'])
    last = c.engine.Cache(specs[-1]['path'])
    total += int((last.labels(np.load(specs[-1]['cells'])['action']) != -100).any(axis=1).sum())
    out = Path(c.read(c.HERE / 'capture-protocol.json')['output']).parent / 'supervised'
    out.mkdir(exist_ok=False)
    features = np.lib.format.open_memmap(out / 'features.npy', mode='w+', dtype='<f4', shape=(total, 1024, 30))
    labels = np.full((total, 120), -100, np.int64)
    deltas = np.full((total, 120), np.nan, np.float32)
    domains = np.empty(total, np.int8)
    rows, cursor = [], 0
    audited = {row['id']: row for row in baseline['rows']}
    for spec in specs:
        cache = c.engine.Cache(spec['path'])
        if spec['domain'] == 'old':
            checked = audited[spec['id']]
            assert c.sha(cache.path / 'queries.csv') == checked['query_sha256']
            assert c.sha(cache.path / 'features.f32') == checked['features_sha256']
        truth = cache.labels(np.load(spec['cells'])['action'])
        selected = np.flatnonzero((truth != -100).any(axis=1))
        native = np.full(truth.shape, np.nan, np.float32)
        for query in cache.rows:
            native[int(query[0]), query[6:9].astype(int)] = query[10::2] - query[9::2]
        assert np.isfinite(native[truth != -100]).all()
        for offset in range(0, len(selected), 32):
            indices = selected[offset:offset+32]
            first = cursor + offset
            features[first:first+len(indices)] = 0
            features[first:first+len(indices), :, :cache.width] = cache.batch(indices).numpy()
        stop = cursor + len(selected)
        labels[cursor:stop, :truth.shape[1]] = truth[selected]
        deltas[cursor:stop, :truth.shape[1]] = native[selected]
        domains[cursor:stop] = int(spec['domain'] == 'meeting')
        rows.extend({'context': spec['id'], 'domain': spec['domain'], 'query': int(index)} for index in selected)
        cursor = stop
    assert cursor == total
    features.flush()
    offset = math.log(c.THRESHOLD / (1-c.THRESHOLD))
    pools = {}
    for domain, number in [('old', 0), ('meeting', 1)]:
        for name, action in [('positive', 1), ('negative', 0)]:
            mask = (labels == action)
            pools[domain+'_'+name] = np.flatnonzero((domains == number) & mask.any(axis=1))
            wrong = deltas < offset if action == 1 else deltas >= offset
            pools[domain+'_hard_'+name] = np.flatnonzero((domains == number) & (mask & wrong).any(axis=1))
            assert len(pools[domain+'_'+name]) > 0
    np.savez_compressed(out / 'labels-and-pools.npz', labels=labels, domains=domains, **pools)
    c.save('supervised-rows.json', rows)
    torch.set_num_threads(1)
    head = c.engine.model()
    checked = np.array([pool[0] for pool in pools.values() if len(pool)])
    with torch.inference_mode():
        logits = head(torch.from_numpy(np.array(features[checked], copy=True)))['action'].reshape(len(checked), -1, 2)
    actual = (logits[..., 1] - logits[..., 0]).numpy()
    known = labels[checked] != -100
    error = float(np.max(np.abs(actual[known] - deltas[checked][known])))
    assert error < 1e-3
    c.save('supervised-inputs.json', {'passed': True, 'queries': total, 'width': 30, 'rows_by_domain': {
        'old': int((domains == 0).sum()), 'meeting': int((domains == 1).sum())},
        'pool_sizes': {name: len(ids) for name, ids in pools.items()},
        'features': str(out / 'features.npy'), 'labels': str(out / 'labels-and-pools.npz'),
        'features_sha256': c.sha(out / 'features.npy'), 'labels_sha256': c.sha(out / 'labels-and-pools.npz'),
        'packed_vs_native_log_odds_max_error': error, 'no_dev_inputs': True})
    config = {'steps': 2000, 'seed': 20261110, 'optimizer': 'AdamW', 'learning_rate': 1e-4,
        'weight_decay': 1e-4, 'betas': [0.9, 0.999], 'epsilon': 1e-8, 'clip_norm': 1., 'cpu_threads': 1,
        'batch': 'For each old/meeting domain and positive/negative group: 4 uniform + 4 original-head hard calls; replacement sampling. Empty hard pool explicitly uses its uniform pool.',
        'loss': 'mean softplus(-(log_odds-logit(fixed_threshold))) for all known positive cells + 2*mean softplus(log_odds-logit(fixed_threshold)) for all known KEEP cells; IGNORE omitted',
        'original_head_output_retention_loss': False, 'deployed_action_heads': 1, 'old_head_veto': False,
        'initial_head_sha256': c.sha(c.engine.ORIGINAL), 'trainable_parameters': 143048,
        'frozen': 'encoder, projector, pool', 'threshold': c.THRESHOLD, 'source_buffer_ms': 100,
        'selection': 'Final checkpoint only. No Dev fitting, checkpoint/threshold/seed/step sweep.',
        'stop': 'Nonfinite loss/gradient, any data or clock mismatch, >600 seconds or >3GiB RSS stops the fit. Failed candidate gates stop this fixed recipe.',
        'quality_gates': {'meeting_KEEP_predicted_seconds_max': .294, 'meeting_positive_coverage_min': .95,
            'old_Train_baseline_target_retention_min': .95, 'old_Train_KEEP_prediction_ratio_max': .5,
            'old_Train_weak_targets_to_recover_min': 1, 'Dev_true_KEEP_source_unique_ms_max': 40,
            'Dev_targets_half_min': 20, 'Dev_previous_targets_retained_min': 19,
            'Dev_new_protected_contact_ms_max': 40, 'Dev_new_protected_contact_fraction_max': .2},
        'sources': {str(path.relative_to(c.ROOT)): c.sha(path) for path in [
            c.HERE / 'PLAN.md', c.HERE / 'prepare_fit.py', c.HERE / 'train.py', c.HERE / 'common.py', c.HERE / 'evaluate.py',
            c.HERE / 'native-train-baseline.json', c.HERE / 'supervised-inputs.json', c.VIEW / 'manifest.json',
            c.PREVIOUS / 'native-prefix-verification.json', frozen / 'manifests/meeting-ec32e540.json']}}
    c.save('training-protocol.json', config)
    print('Joint training protocol frozen; supervised queries', total, 'packed error', error, flush=True)


if __name__ == '__main__': main()
