#!/usr/bin/env python3
"""Controlled response-subtype supervision experiment; frozen noncausal features only."""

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
from response_head import action_probabilities, array_digest, initial_head, load_data
from train_pretrained import predict


def score(probabilities, row, thresholds, core, destination):
    action = action_probabilities(probabilities)
    valid = row['targets'] >= 0
    loss = float(-np.log(np.maximum(action[valid, row['targets'][valid]].astype(np.float64), 1e-30)).mean())
    expanded = expand_probabilities(action, len(row['labels']))
    ready = (np.arange(len(expanded)) + 1) * .01
    context = np.repeat(row['context_end'], 2)[:len(expanded)]
    np.savez_compressed(destination, probabilities_20ms=probabilities, action_probabilities_10ms=expanded,
                        required_source_context_end=context)
    response_mask = np.repeat(row['sidecar']['eligible_backchannel_mask'], 160)
    results = []
    for threshold in thresholds:
        gain = render_gain(len(expanded) * 160, decisions(renderer_probabilities(expanded), ready, threshold), core)
        result = {'threshold': threshold, **assess(gain, row['labels'], row['source']['events'], row['normal'], row['uncertain'])}
        result['gain_sha256'] = array_digest(gain)
        result['eligible_backchannel_attenuated_seconds'] = float(np.count_nonzero(response_mask & (gain <= 10 ** (-6 / 20))) / 16000)
        results.append(result)
    return loss, {'scope': 'OFFLINE counterfactual immediate availability; unchanged noncausal feature context',
                  'predictions': str(destination), 'predictions_sha256': digest(destination),
                  'eligible_backchannel_seconds': float(response_mask.sum() / 16000), 'threshold_results': results}


def preflight(plan, plan_path, sources_path, rows, summary, fraction, state, core):
    output = plan_path.parent / 'preflight'
    output.mkdir(exist_ok=False)
    development = rows['development'][0]
    reports, probabilities, heads = {}, {}, {}
    for arm in plan['arms']:
        head = initial_head(state, arm, fraction)
        heads[arm] = head
        probabilities[arm] = predict(head, development['features'])
        loss, result = score(probabilities[arm], development, plan['thresholds'], core, output / (arm + '.npz'))
        reports[arm] = {'binary_development_loss': loss, 'score': result,
                        'parameters': sum(p.numel() for p in head.parameters()),
                        'initial_tensor_sha256': {k: array_digest(v.numpy()) for k, v in head.state_dict().items()}}
    differences = {}
    for arm in plan['arms'][1:]:
        differences[arm] = float(np.abs(action_probabilities(probabilities[arm]) - probabilities['binary']).max())
        if differences[arm] > plan['probability_atol'] or reports[arm]['score']['threshold_results'] != reports['binary']['score']['threshold_results']:
            raise ValueError('Initial keep subdivision changed the reference gains')
    author_difference = float(np.abs(probabilities['binary'] - development['author_probabilities']).max())
    if author_difference > plan['probability_atol']:
        raise ValueError('Cached author head did not reproduce author probabilities')
    for key, value in heads['response'].state_dict().items():
        if not torch.equal(value, heads['random_control'].state_dict()[key]):
            raise ValueError('Three-class controls do not share identical initial tensors')
    target_files = []
    for row in rows['train']:
        path = output / (row['source']['session'] + '-targets.npz')
        np.savez_compressed(path, **row['arm_targets'])
        target_files.append({'session': row['source']['session'], 'path': str(path), 'sha256': digest(path)})
    gradients = {}
    row = rows['train'][0]
    indices = np.flatnonzero(row['arm_targets']['binary'] >= 0)[:4096]
    x = torch.from_numpy(np.array(row['features'][indices]))
    for arm, head in heads.items():
        loss = torch.nn.functional.cross_entropy(head(x), torch.from_numpy(row['arm_targets'][arm][indices]))
        loss.backward()
        gradients[arm] = {k: float(p.grad.norm()) for k, p in head.named_parameters()}
        if not torch.isfinite(loss) or any(not torch.isfinite(p.grad).all() or not p.grad.norm() > 0 for p in head.parameters()):
            raise ValueError('Initial real-data loss or gradients are invalid')
    result = {'passed': True, 'plan_sha256': digest(plan_path), 'execution_sources_sha256': digest(sources_path),
              'training_summary': summary, 'response_fraction_among_keep': fraction,
              'target_files': target_files, 'initial_reports': reports,
              'initial_aggregate_probability_max_difference': differences,
              'author_probability_max_difference': author_difference, 'real_batch_gradient_norms': gradients}
    (output / 'report.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'preflight': 'passed', 'response_fraction': fraction, 'summary': summary}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--sources', required=True, type=Path)
    parser.add_argument('--arm', choices=['binary', 'response', 'random_control'])
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    if args.preflight == (args.arm is not None):
        parser.error('Select either --preflight or one --arm')
    plan = json.loads(args.plan.read_text())
    sources = json.loads(args.sources.read_text())
    for path, expected in {**plan['source_inputs_sha256'], **sources}.items():
        if digest(path) != expected:
            raise ValueError('Frozen source changed: ' + path)
    config = plan['training']
    torch.set_num_threads(config['threads'])
    torch.manual_seed(config['seed'])
    cache, rows, summary, fraction = load_data(plan)
    if digest(cache['author_head']) != plan['author_head_sha256'] or cache['author_head'] != plan['author_head']:
        raise ValueError('Author head identity changed')
    state = torch.load(plan['author_head'], weights_only=True)
    core = load_core(Path(plan['core']))
    if args.preflight:
        preflight(plan, args.plan, args.sources, rows, summary, fraction, state, core)
        return
    preflight_path = args.plan.parent / 'preflight/report.json'
    checked = json.loads(preflight_path.read_text())
    if (not checked['passed'] or checked['training_summary'] != summary or
            checked['response_fraction_among_keep'] != fraction or checked['plan_sha256'] != digest(args.plan) or
            checked['execution_sources_sha256'] != digest(args.sources)):
        raise ValueError('Preflight binding changed')
    output = Path(plan['output_root']) / args.arm
    output.mkdir(parents=True, exist_ok=False)
    snapshot = output / 'source'
    snapshot.mkdir()
    for path in sources:
        target = snapshot / Path(path).name
        if target.exists():
            raise ValueError('Source snapshot basename collision')
        target.write_bytes(Path(path).read_bytes())
    train, development = rows['train'], rows['development'][0]
    xs = np.concatenate([r['features'][r['arm_targets']['binary'] >= 0] for r in train])
    ys = np.concatenate([r['arm_targets'][args.arm][r['arm_targets']['binary'] >= 0] for r in train])
    head = initial_head(state, args.arm, fraction)
    optimizer = torch.optim.AdamW(head.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    rng = np.random.default_rng(config['seed'])
    sampled = hashlib.sha256()
    sampled_counts = np.zeros(3, dtype=np.int64)
    history, candidates = [], []
    started = time.perf_counter()
    for epoch in range(config['epochs'] + 1):
        if epoch:
            losses = []
            for _ in range(config['steps_per_epoch']):
                indices = rng.integers(len(ys), size=config['batch_frames'])
                sampled.update(indices.astype('<i8').tobytes())
                sampled_counts += np.bincount(ys[indices], minlength=3)
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.cross_entropy(head(torch.from_numpy(xs[indices])), torch.from_numpy(ys[indices]))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), config['gradient_clip'])
                optimizer.step()
                losses.append(loss.item())
            history.append({'epoch': epoch, 'categorical_training_loss': float(np.mean(losses)),
                            'elapsed_seconds': time.perf_counter() - started})
        if epoch in plan['evaluation_epochs']:
            checkpoint = output / f'head-epoch-{epoch}.pt'
            torch.save(head.state_dict(), checkpoint)
            loss, report = score(predict(head, development['features']), development, plan['thresholds'], core,
                                 output / f'development-epoch-{epoch}.npz')
            if epoch == 0 and report['threshold_results'] != checked['initial_reports'][args.arm]['score']['threshold_results']:
                raise ValueError('Initial gain reference changed before optimization')
            candidate = {'epoch': epoch, 'development_loss': loss, 'report': report,
                         'checkpoint': str(checkpoint), 'checkpoint_sha256': digest(checkpoint)}
            candidates.append(candidate)
            (output / f'epoch-{epoch}.json').write_text(json.dumps(candidate, indent=2) + '\n')
            print(json.dumps({'arm': args.arm, 'epoch': epoch, 'binary_development_loss': loss,
                              'max_clean': max(r['provisionally_clean_effective_events'] for r in report['threshold_results']),
                              'elapsed_seconds': time.perf_counter() - started}), flush=True)
        (output / 'progress.json').write_text(json.dumps({'history': history, 'evaluated_epochs': [c['epoch'] for c in candidates]}) + '\n')
    result = {'scope': 'Frozen noncausal encoder with binary, response-subtype or random-control head; no streaming claim',
              'arm': args.arm, 'plan': plan, 'plan_sha256': digest(args.plan), 'execution_sources_sha256': digest(args.sources),
              'preflight_sha256': digest(preflight_path), 'trainable_parameters': sum(p.numel() for p in head.parameters()),
              'response_fraction_among_keep': fraction, 'training_summary': summary,
              'training_class_counts': np.bincount(ys, minlength=3).tolist(),
              'sampled_class_counts': sampled_counts.tolist(), 'sampling_sha256': sampled.hexdigest(),
              'history': history, 'candidates': candidates,
              **summarize(candidates, plan['minimum_coverage'], plan['maximum_normal_runs_per_hour']),
              'source_sha256': sources, 'research_control_only': args.arm == 'random_control',
              'pilot_evaluated': False, 'human_boundary_review_completed': False, 'chinese_quality_verified': False,
              'streaming_verified': False, 'model_enabled': False, 'mvp_acceptance_verified': False}
    (output / 'report.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
