"""Fixed-threshold, single-head prediction gates; no checkpoint selection."""
import argparse
from collections import defaultdict
import numpy as np
import torch
import common as c


def compare_targets(rows):
    lost, recovered = [], []
    for row in rows:
        for before, after in zip(row['before']['targets'], row['after']['targets'], strict=True):
            assert before['id'] == after['id']
            detail = {'context': row['id'], 'kind': row.get('kind'),
                      'id': after['id'], 'before': before['fraction'], 'after': after['fraction']}
            if before['covered_half'] and not after['covered_half']: lost.append(detail)
            if not before['covered_half'] and after['covered_half']: recovered.append(detail)
    return {'before_half': sum(t['covered_half'] for r in rows for t in r['before']['targets']),
            'after_half': sum(t['covered_half'] for r in rows for t in r['after']['targets']),
            'lost': lost, 'recovered': recovered}


def evaluate_context(head, row, cache, job, count, output):
    old = cache.rows[:, 9:].reshape(-1, 3, 2)
    new = cache.evaluate(head)
    assert np.isfinite(new).all()
    with (output / (str(row['id']) + '.npz')).open('xb') as stream:
        np.savez_compressed(stream, logits=new)
    old_mask = c.engine.prediction(cache, old, count)
    new_mask = c.engine.prediction(cache, new, count)
    result = {'id': str(row['id']), 'kind': row.get('kind'),
              'synthetic_zero': bool(job.get('synthetic_zero')),
              'before': c.mask_stats(job, old_mask), 'after': c.mask_stats(job, new_mask),
              'baseline_commands': int((c.engine.probabilities(old) >= c.THRESHOLD).sum()),
              'updated_commands': int((c.engine.probabilities(new) >= c.THRESHOLD).sum()),
              'logits_sha256': c.sha(output / (str(row['id']) + '.npz')),
              'query_sha256': c.sha(cache.path / 'queries.csv')}
    return result, old_mask, new_mask


def train(head, gates, output):
    data = c.read(c.VIEW / 'manifest.json')
    baseline = c.read(c.HERE / 'native-train-baseline.json')
    audited = {r['id']: r for r in baseline['rows']}
    results, unique, unlocated = [], [defaultdict(list), defaultdict(list)], [0, 0]
    for row in data['train']:
        cache = c.engine.Cache(row['cache'])
        assert c.sha(cache.path / 'queries.csv') == audited[row['id']]['query_sha256']
        assert c.sha(cache.path / 'features.f32') == audited[row['id']]['features_sha256']
        result, old, new = evaluate_context(head, row, cache, row['job'], row['samples16'] * 3, output)
        assert result['before'] == audited[row['id']]['score']
        results.append(result)
        for i, mask in enumerate((old, new)):
            job = row['job']
            if 'origin' in job and 'source_sha256' in job:
                unique[i][job['source_sha256']].extend(c.keep_source_spans(job, mask))
            else:
                unlocated[i] += result['before' if i == 0 else 'after']['true_keep_predicted_samples']
    targets = compare_targets(results)
    before_keep = sum(r['before']['true_keep_predicted_samples'] for r in results)
    after_keep = sum(r['after']['true_keep_predicted_samples'] for r in results)
    meeting_cache = c.engine.Cache(data['meeting']['cache'])
    old = meeting_cache.rows[:, 9:].reshape(-1, 3, 2)
    new = meeting_cache.evaluate(head)
    with (output / 'meeting.npz').open('xb') as stream: np.savez_compressed(stream, logits=new)
    meeting = {'before': c.engine.meeting_score(meeting_cache, old),
               'after': c.engine.meeting_score(meeting_cache, new)}
    meeting_known = meeting['after']['known']
    checks = {
        'meeting_keep': meeting_known['keep']['predicted_seconds'] <= gates['meeting_KEEP_predicted_seconds_max'],
        'meeting_positive': meeting_known['weaken']['coverage'] >= gates['meeting_positive_coverage_min'],
        'old_target_retention': (targets['before_half'] - len(targets['lost'])) / targets['before_half'] >= gates['old_Train_baseline_target_retention_min'],
        'old_keep_reduction': after_keep <= gates['old_Train_KEEP_prediction_ratio_max'] * before_keep,
        'old_weak_recovered': len(targets['recovered']) >= gates['old_Train_weak_targets_to_recover_min'],
    }
    return {'passed': all(checks.values()), 'checks': checks, 'contexts': len(results),
            'targets': targets, 'meeting': meeting, 'rows': results,
            'KEEP_ms_context_sum': {'before': before_keep / 48, 'after': after_keep / 48},
            'KEEP_ms_source_unique_where_locatable': {
                name: sum(c.union_length(spans) for spans in values.values()) / 48
                for name, values in zip(('before', 'after'), unique)},
            'KEEP_ms_unlocated_context_sum': dict(zip(('before', 'after'), (x / 48 for x in unlocated))),
            'by_kind': {kind: {'contexts': sum(r['kind'] == kind for r in results),
                **compare_targets([r for r in results if r['kind'] == kind]),
                'KEEP_ms_context_sum': {name: sum(r[name]['true_keep_predicted_samples'] for r in results if r['kind'] == kind) / 48
                                        for name in ('before', 'after')}} for kind in sorted({r['kind'] for r in results})},
            'scope': 'Training/adaptation checks only. Unknown ignored; prediction coverage is not actual attenuation or independent recall.'}


def dev(head, gates, output):
    assert c.read(c.HERE / 'train-evaluation.json')['passed'], 'Do not use Dev to rescue a failed Train recipe.'
    view = c.read(c.VIEW / 'manifest.json')
    manifest = c.VIEW / view['development']['manifest']
    assert c.sha(manifest) == view['development']['manifest_sha256']
    contexts = c.read(manifest)['contexts']
    source = c.read(c.PREVIOUS / 'dev-sources.json')['rows']
    results, unique, new_keep = [], [defaultdict(list), defaultdict(list)], []
    for row in contexts:
        job = row['source_context']; key = 'dev-' + str(row['id'])
        cache = c.engine.Cache(key)
        assert c.sha(cache.path / 'analysis16.f32') == source[key]['pcm_sha256']
        assert job.get('source_safe_spans') == source[key]['job'].get('source_safe_spans')
        assert job.get('origin') == source[key]['job'].get('origin')
        result, old, new = evaluate_context(head, row, cache, job, job['samples'] * 3, output)
        for before, after in zip(result['before']['protected'], result['after']['protected'], strict=True):
            assert before['id'] == after['id']
            if before['predicted_samples'] == 0 and after['predicted_samples'] > 0:
                new_keep.append({'context': row['id'], **after})
        for i, mask in enumerate((old, new)):
            if not job.get('synthetic_zero'):
                unique[i][job['source_sha256']].extend(c.keep_source_spans(job, mask))
        results.append(result)
    targets = compare_targets(results)
    keep_ms = [sum(c.union_length(spans) for spans in group.values()) / 48 for group in unique]
    assert targets['before_half'] == 20 and abs(keep_ms[0] - 40) < 1e-6
    zero_hits = [r['id'] for r in results if r['synthetic_zero'] and r['updated_commands']]
    checks = {'true_keep_source_unique': keep_ms[1] <= gates['Dev_true_KEEP_source_unique_ms_max'],
              'target_total': targets['after_half'] >= gates['Dev_targets_half_min'],
              'target_retention': targets['before_half'] - len(targets['lost']) >= gates['Dev_previous_targets_retained_min'],
              'new_protected_contact': all(r['predicted_samples'] / 48 <= gates['Dev_new_protected_contact_ms_max']
                  and r['fraction'] <= gates['Dev_new_protected_contact_fraction_max'] for r in new_keep),
              'synthetic_silence': not zero_hits}
    return {'passed': all(checks.values()), 'checks': checks, 'contexts': len(results),
            'targets': targets, 'new_protected_hits': new_keep, 'rows': results,
            'KEEP_ms_source_unique': dict(zip(('before', 'after'), keep_ms)),
            'scope': 'Fixed, previously exposed Dev regression. No Dev fitting; not blind generalization.'}


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('stage', choices=['train', 'dev'])
    stage = parser.parse_args().stage
    protocol = c.read(c.HERE / 'training-protocol.json')
    training = c.read(c.HERE / 'training-result.json')
    assert training['completed'] and c.sha(c.HERE / 'model.npz') == training['model_sha256']
    torch.set_num_threads(1)
    head = c.engine.model(c.HERE / 'model.npz')
    output = c.HERE / (stage + '-logits'); output.mkdir(exist_ok=False)
    report = (train if stage == 'train' else dev)(head, protocol['quality_gates'], output)
    report.update({'model_sha256': training['model_sha256'], 'single_head': True, 'old_head_veto': False,
                   'threshold': c.THRESHOLD, 'script_sha256': c.sha(__file__),
                   'actual_attenuation_evaluated': False, 'product_changed': False})
    c.save(stage + '-evaluation.json', report)
    print(stage, report['checks'], 'targets', report['targets'], flush=True)


if __name__ == '__main__': main()
