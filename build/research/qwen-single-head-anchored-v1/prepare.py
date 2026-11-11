"""Reuse reviewed supervision and add unlabeled-output anchors plus analytic silence."""
from pathlib import Path
import math
import numpy as np
import torch
import common as c

OLD = c.HERE.parent / 'qwen-single-head-joint-prefix-v1'
OUT = Path('/Volumes/Inbox/Hearlo/experiments/qwen-single-head-anchored-v1')


def native_deltas(cache):
    values = np.full((len(cache.calls), cache.width * 4), np.nan, np.float32)
    for row in cache.rows:
        values[int(row[0]), row[6:9].astype(int)] = row[10::2] - row[9::2]
    return values


def main():
    data = c.read(c.VIEW / 'manifest.json')
    baseline = c.read(c.HERE / 'native-train-baseline.json')
    assert baseline['passed'] and c.sha(c.VIEW / 'manifest.json') == baseline['dataset_manifest_sha256']
    audited = {r['id']: r for r in baseline['rows']}
    prior = c.read(OLD / 'supervised-inputs.json')
    assert c.sha(prior['features']) == prior['features_sha256']
    assert c.sha(prior['labels']) == prior['labels_sha256']
    specs = []
    for row in data['train']:
        cache = c.engine.Cache(row['cache'])
        assert c.sha(cache.path / 'queries.csv') == audited[row['id']]['query_sha256']
        assert c.sha(cache.path / 'features.f32') == audited[row['id']]['features_sha256']
        assert c.sha(c.VIEW / row['labels']) == row['labels_sha256']
        labels = cache.labels(np.load(c.VIEW / row['labels'])['action'])
        delta = native_deltas(cache)
        unknown = np.isfinite(delta) & (labels == -100)
        available = np.flatnonzero(unknown.any(axis=1))
        if len(available):
            selected = available[np.linspace(0, len(available)-1, math.ceil(len(available)/10), dtype=int)]
            specs.append((row, selected))
    total = sum(len(ids) for row, ids in specs)
    path = OUT / 'anchor-features.npy'; assert not path.exists()
    features = np.lib.format.open_memmap(path, mode='w+', dtype='<f4', shape=(total, 1024, 30))
    targets = np.full((total, 120), np.nan, np.float32)
    records = []; cursor = 0
    for row, selected in specs:
        cache = c.engine.Cache(row['cache'])
        labels = cache.labels(np.load(c.VIEW / row['labels'])['action'])
        delta = native_deltas(cache); delta[labels != -100] = np.nan
        stop = cursor + len(selected)
        features[cursor:stop] = 0
        features[cursor:stop, :, :cache.width] = cache.batch(selected).numpy()
        targets[cursor:stop, :cache.width * 4] = delta[selected]
        records.extend({'context': row['id'], 'query': int(i)} for i in selected)
        cursor = stop
    features.flush(); assert cursor == total and np.isfinite(targets).any(axis=1).all()
    np.save(OUT / 'anchor-targets.npy', targets)
    c.save('anchor-rows.json', records)
    torch.set_num_threads(1)
    head = c.engine.model(); selected = np.linspace(0, total-1, 16, dtype=int)
    with torch.inference_mode():
        actual = head(torch.from_numpy(np.array(features[selected], copy=True)))['action'].reshape(16, -1, 2).numpy()
    actual = actual[..., 1] - actual[..., 0]; known = np.isfinite(targets[selected])
    error = float(np.max(np.abs(actual[known] - targets[selected][known])))
    assert error < 1e-3
    zero = c.engine.Cache(str(OUT / 'native/zero10'))
    assert np.array_equal(np.fromfile(zero.path / 'analysis16.f32', dtype='<f4'), np.zeros(160000, np.float32))
    truth = zero.labels(np.zeros(500, np.int64)); old = zero.rows[:, 9:].reshape(-1, 3, 2)
    zero_error = float(np.max(np.abs(zero.evaluate(head) - old)))
    assert zero_error < 1e-3 and not (c.engine.probabilities(old) >= c.THRESHOLD).any()
    np.save(OUT / 'zero-features.npy', zero.batch(np.arange(len(zero.calls))).numpy())
    np.save(OUT / 'zero-labels.npy', truth)
    filenames = ['anchor-features.npy', 'anchor-targets.npy', 'zero-features.npy', 'zero-labels.npy']
    inputs = {'passed': True, 'prior_supervised_inputs': prior, 'anchor_calls': total,
              'anchor_truth_labels_added': 0, 'anchor_scope': 'Native emitted positions with human IGNORE only',
              'zero_calls': len(zero.calls), 'zero_duration_seconds': 10, 'zero_truth': 'Analytic exact zero, synthetic Train only',
              'anchor_native_max_error': error, 'zero_native_max_error': zero_error,
              'new_files': {name: {'path': str(OUT / name), 'sha256': c.sha(OUT / name)} for name in filenames},
              'Dev_used_for_training': False, 'new_audio_uploaded': False}
    c.save('inputs.json', inputs)
    config = c.read(OLD / 'training-protocol.json')
    config['loss'] += ' + 1*unknown-native-anchor Bernoulli cross entropy + 1*synthetic-zero negative softplus'
    config.update(additional_anchor_batch=16, additional_zero_batch=4,
                  anchor_loss_weight=1., zero_loss_weight=1.,
                  original_head_output_retention_loss='Soft Bernoulli targets at fixed-threshold-relative margin, only IGNORE native Train cells; not a deployed veto.',
                  sources={str(p.relative_to(c.ROOT)): c.sha(p) for p in [
                      c.HERE / n for n in ['PLAN.md', 'prepare.py', 'train.py', 'common.py', 'evaluate.py',
                                          'inputs.json', 'native-train-baseline.json']]})
    for path in [c.VIEW / 'manifest.json', OLD / 'training-protocol.json']:
        config['sources'][str(path.relative_to(c.ROOT))] = c.sha(path)
    c.save('training-protocol.json', config)
    print('Frozen inputs', total, 'unlabeled anchors;', len(zero.calls), 'synthetic zero calls', flush=True)


if __name__ == '__main__': main()
