#!/usr/bin/env python3
"""Adapt only the supervised author's binary head to conservative English actions."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from evaluate_filledpause import digest, renderer_probabilities
from evaluate_pretrained_checkpoints import summarize
from native_render import assess, decisions, load_core, render_gain
from pretrained_features import expand_probabilities
from train_pretrained import development_loss, predict


def paired_action_targets(labels):
    binary = np.where(labels < 0, -100, (labels >= 2).astype(np.int64))
    result = np.full((len(labels) + 1) // 2, -100, dtype=np.int64)
    pairs = binary[:len(binary) // 2 * 2].reshape(-1, 2)
    agree = (pairs[:, 0] >= 0) & (pairs[:, 0] == pairs[:, 1])
    result[:len(pairs)][agree] = pairs[agree, 0]
    return result


def author_head(state):
    head = torch.nn.Linear(state['weight'].shape[1], 2)
    head.load_state_dict(state, strict=True)
    return head


def load_rows(plan, cache):
    manifest = json.loads(Path(plan['dataset']).read_text())
    sources = {r['session']: r for r in manifest['sessions']}
    if [r['session'] for r in cache['sessions']] != plan['sessions']:
        raise ValueError('Feature sessions differ from the fixed plan')
    rows = {}
    for record in cache['sessions']:
        row = sources[record['session']]
        if row['split'] not in ('train', 'development'):
            raise ValueError('Head adaptation never reads pilot')
        label_path = Path(plan['dataset']).parent / row['features_file']
        for path, expected in [(label_path, row['features_sha256']),
                               (record['features'], record['features_sha256']),
                               (record['author_predictions'], record['author_predictions_sha256'])]:
            if digest(path) != expected:
                raise ValueError(f'Feature or label source changed: {path}')
        with np.load(label_path) as data, np.load(record['author_predictions']) as original:
            entry = {'source': row, 'features': np.load(record['features'], mmap_mode='r'),
                     'labels': data['labels'], 'normal': data['normal_mask'], 'uncertain': data['uncertain_mask'],
                     'context_end': original['context_end'], 'author_probabilities': original['probabilities']}
        entry['targets'] = paired_action_targets(entry['labels'])
        if entry['features'].shape != (len(entry['targets']), 1024):
            raise ValueError('Feature/action frame grid differs')
        rows.setdefault(row['split'], []).append(entry)
    if len(rows.get('development', [])) != 1:
        raise ValueError('Require exactly one development session')
    return manifest, rows


def score(head, row, thresholds, core, destination):
    p = expand_probabilities(predict(head, row['features']), len(row['labels']))
    ready = (np.arange(len(p)) + 1) * .01
    context = np.repeat(row['context_end'], 2)[:len(p)]
    np.savez_compressed(destination, probabilities=p, required_source_context_end=context)
    results = []
    for threshold in thresholds:
        gain = render_gain(len(p) * 160, decisions(renderer_probabilities(p), ready, threshold), core)
        results.append({'threshold': threshold, **assess(gain, row['labels'], row['source']['events'],
                                                         row['normal'], row['uncertain'])})
    return {'scope': 'Offline counterfactual immediate availability; NOT streaming',
            'session': row['source']['session'], 'predictions': str(destination),
            'predictions_sha256': digest(destination), 'threshold_results': results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--training-sources', required=True, type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    output = Path(plan['training_output'])
    if output.exists():
        parser.error('Training output exists; preserve previous results')
    training_sources = json.loads(args.training_sources.read_text())
    for name, expected in {**plan['source_sha256'], **training_sources['source_sha256']}.items():
        if digest(name) != expected:
            raise ValueError(f'Planned source changed: {name}')
    feature_manifest = Path(plan['feature_output']) / 'features.json'
    cache = json.loads(feature_manifest.read_text())
    if cache['plan'] != plan:
        raise ValueError('Feature plan differs from training plan')
    for name, expected in cache['source_sha256'].items():
        if digest(name) != expected:
            raise ValueError(f'Cached source changed: {name}')
    if digest(cache['author_head']) != cache['author_head_sha256']:
        raise ValueError('Author head changed')
    manifest, rows = load_rows(plan, cache)
    train, development = rows['train'], rows['development'][0]
    xs = np.concatenate([r['features'][r['targets'] >= 0] for r in train])
    ys = np.concatenate([r['targets'][r['targets'] >= 0] for r in train])
    torch.set_num_threads(2)
    config = plan['training']
    torch.manual_seed(config['seed'])
    rng = np.random.default_rng(config['seed'])
    head = author_head(torch.load(cache['author_head'], weights_only=True)).eval()
    weights = torch.ones(2)
    core = load_core(Path(plan['core']))
    output.mkdir(parents=True)
    source_dir = output / 'source'
    source_dir.mkdir()
    for name in ('adapt_filledpause_head.py', 'evaluate_filledpause.py', 'evaluate_pretrained_checkpoints.py',
                 'pretrained_features.py', 'native_render.py', 'train_pretrained.py'):
        (source_dir / name).write_bytes(Path(__file__).with_name(name).read_bytes())
    original = json.loads(Path(plan['author_report']).read_text())
    baseline = score(head, development, plan['thresholds'], core, output / 'development-epoch-0.npz')
    actual = predict(head, development['features'])
    np.testing.assert_allclose(actual, development['author_probabilities'], atol=2e-6, rtol=2e-5)
    parity = {'max_probability_difference': float(np.abs(actual - development['author_probabilities']).max()),
              'all_native_scores_exact': baseline['threshold_results'] == original['threshold_results']}
    (output / 'author-reference.json').write_text(json.dumps(parity, indent=2) + '\n')
    if not parity['all_native_scores_exact']:
        raise ValueError('Initial head did not reproduce original gain scores; stop before updates')
    initial_loss = development_loss(head, [development], weights)
    checkpoint = output / 'head-epoch-0.pt'
    torch.save(head.state_dict(), checkpoint)
    candidates = [{'epoch': 0, 'development_loss': initial_loss, 'report': baseline,
                   'checkpoint': str(checkpoint), 'checkpoint_sha256': digest(checkpoint)}]
    optimizer = torch.optim.AdamW(head.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    best, bad, lr_bad = initial_loss, 0, 0
    history, sampled = [], hashlib.sha256()
    sampled_counts = np.zeros(2, dtype=np.int64)
    started = time.perf_counter()
    stop_reason = 'maximum_epochs'
    for epoch in range(1, config['max_epochs'] + 1):
        head.train()
        losses, rate = [], optimizer.param_groups[0]['lr']
        for _ in range(config['steps_per_epoch']):
            indices = rng.integers(len(ys), size=config['batch_frames'])
            sampled.update(indices.astype('<i8').tobytes())
            sampled_counts += np.bincount(ys[indices], minlength=2)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(head(torch.from_numpy(xs[indices])), torch.from_numpy(ys[indices]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), config['gradient_clip'])
            optimizer.step()
            losses.append(loss.item())
        head.eval()
        dev_loss = development_loss(head, [development], weights)
        checkpoint = output / f'head-epoch-{epoch}.pt'
        torch.save(head.state_dict(), checkpoint)
        metrics = score(head, development, plan['thresholds'], core, output / f'development-epoch-{epoch}.npz')
        candidates.append({'epoch': epoch, 'development_loss': dev_loss, 'report': metrics,
                           'checkpoint': str(checkpoint), 'checkpoint_sha256': digest(checkpoint)})
        if dev_loss < best - config['minimum_development_improvement']:
            best, bad, lr_bad = dev_loss, 0, 0
        else:
            bad += 1
            lr_bad += 1
            if lr_bad >= config['lr_patience']:
                optimizer.param_groups[0]['lr'] *= config['lr_factor']
                lr_bad = 0
        record = {'epoch': epoch, 'train_loss': float(np.mean(losses)), 'development_loss': dev_loss,
                  'learning_rate': rate, 'next_learning_rate': optimizer.param_groups[0]['lr'],
                  'without_improvement': bad, 'elapsed_seconds': time.perf_counter() - started}
        history.append(record)
        (output / f'epoch-{epoch}.json').write_text(json.dumps({'history': record, 'candidate': candidates[-1]}, indent=2) + '\n')
        print(json.dumps({**record, 'maximum_clean_events': max(r['provisionally_clean_effective_events']
                          for r in metrics['threshold_results'])}), flush=True)
        if bad >= config['early_stopping_patience']:
            stop_reason = 'development_plateau'
            break
    result = {'scope': 'English action-head adaptation on frozen noncausal author features; weak labels only',
              'plan': plan, 'feature_manifest': str(feature_manifest), 'feature_manifest_sha256': digest(feature_manifest),
              'resource': cache['resource'], 'initial_reference': parity, 'initial_development_loss': initial_loss,
              'trainable_parameters': sum(p.numel() for p in head.parameters()),
              'training_target_counts_20ms': np.bincount(ys, minlength=2).tolist(),
              'sampled_target_counts_20ms': sampled_counts.tolist(), 'sampling_sha256': sampled.hexdigest(),
              'history': history, 'stop_reason': stop_reason, 'candidates': candidates,
              **summarize(candidates, plan['minimum_coverage'], plan['maximum_normal_runs_per_hour']),
              'source_sha256': {**plan['source_sha256'], **training_sources['source_sha256'],
                  str(args.plan): digest(args.plan), str(args.training_sources): digest(args.training_sources),
                  **{str(p): digest(p) for p in source_dir.iterdir()}},
              'data_license': manifest['license'], 'data_attribution': manifest['attribution'],
              'pilot_evaluated': False, 'human_labels_verified': False, 'chinese_quality_verified': False,
              'streaming_verified': False, 'model_enabled': False, 'mvp_acceptance_verified': False}
    (output / 'report.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
