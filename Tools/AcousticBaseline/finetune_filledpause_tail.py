"""Compare a frozen-encoder head and two-block adaptation on identical windows."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from transformers import Wav2Vec2BertConfig

from adapt_filledpause_head import paired_action_targets
from evaluate_filledpause import digest, renderer_probabilities
from evaluate_pretrained_checkpoints import summarize
from filledpause_tail import FilledPauseTail
from native_render import assess, decisions, load_core, render_gain
from pretrained_features import expand_probabilities


def learning_rate_factor(step, config):
    total = config['max_epochs'] * config['steps_per_epoch']
    warmup = config['warmup_steps']
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / (total - warmup - 1)
    floor = config['minimum_lr_factor']
    return floor + (1 - floor) * .5 * (1 + math.cos(math.pi * progress))


def load_rows(plan, cache):
    manifest = json.loads(Path(plan['dataset']).read_text())
    source_rows = {r['session']: r for r in manifest['sessions']}
    if cache['plan'] != plan or [r['session'] for r in cache['sessions']] != plan['sessions']:
        raise ValueError('Prefix cache differs from the fixed plan')
    result = {}
    for record in cache['sessions']:
        source = source_rows[record['session']]
        if source['split'] not in ('train', 'development'):
            raise ValueError('No pilot session is allowed')
        for key in ('features', 'author_features', 'author_predictions', 'label_path'):
            hash_key = 'label_sha256' if key == 'label_path' else key + '_sha256'
            if digest(record[key]) != record[hash_key]:
                raise ValueError(f'Session source changed: {record[key]}')
        if record['label_sha256'] != source['features_sha256']:
            raise ValueError('Label revision differs from the source dataset')
        with np.load(record['label_path']) as labels, np.load(record['author_predictions']) as original:
            row = {'source': source, 'windows': record['windows'],
                   'features': np.load(record['features'], mmap_mode='r'),
                   'author_features': np.load(record['author_features'], mmap_mode='r'),
                   'labels': labels['labels'], 'normal': labels['normal_mask'], 'uncertain': labels['uncertain_mask'],
                   'author_probabilities': original['probabilities'], 'context_end': original['context_end']}
        row['targets'] = paired_action_targets(row['labels'])
        if len(row['targets']) != len(row['author_features']):
            raise ValueError('Label and final-feature grids differ')
        result.setdefault(source['split'], []).append(row)
    if len(result.get('train', [])) != 8 or len(result.get('development', [])) != 1:
        raise ValueError('Require eight training sessions and one development session')
    return manifest, result


def eligible_windows(rows, config):
    choices = []
    for index, row in enumerate(rows):
        for window_index, w in enumerate(row['windows']):
            if (w['end'] - w['start'] != config['central_frames']
                    or w['start'] - w['left'] != config['context_frames']
                    or w['right'] - w['end'] != config['context_frames'] or not w['complete_source']):
                continue
            if np.count_nonzero(row['targets'][w['start']:w['end']] >= 0) >= config['minimum_valid_central_frames']:
                choices.append((index, window_index))
    if not choices:
        raise ValueError('No complete labeled training windows')
    return choices


def batch(rows, eligible, choices, adapt_encoder):
    xs, ys = [], []
    for choice in choices:
        row_index, window_index = eligible[int(choice)]
        row = rows[row_index]
        w = row['windows'][window_index]
        if adapt_encoder:
            xs.append(row['features'][w['offset']:w['offset'] + w['right'] - w['left']])
        else:
            xs.append(row['author_features'][w['start']:w['end']])
        ys.append(row['targets'][w['start']:w['end']])
    return np.stack(xs), np.stack(ys)


def infer_row(tail, row, adapt_encoder, device):
    tail.eval()
    probabilities = np.empty((len(row['targets']), 2), dtype=np.float32)
    loss_sum, valid_count = 0.0, 0
    with torch.inference_mode():
        for w in row['windows']:
            if adapt_encoder:
                x = np.array(row['features'][w['offset']:w['offset'] + w['right'] - w['left']], copy=True)
                logits = tail(torch.from_numpy(x[None]).to(device))[0, w['start'] - w['left']:w['end'] - w['left']]
            else:
                x = np.array(row['author_features'][w['start']:w['end']], copy=True)
                logits = tail.classifier(torch.from_numpy(x).to(device))
            y = row['targets'][w['start']:w['end']]
            probabilities[w['start']:w['end']] = logits.softmax(-1).cpu().numpy()
            valid = int(np.count_nonzero(y >= 0))
            if valid:
                loss_sum += torch.nn.functional.cross_entropy(logits, torch.from_numpy(y).to(device), ignore_index=-100, reduction='sum').item()
                valid_count += valid
    if not valid_count or not np.isfinite(probabilities).all():
        raise ValueError('Invalid development inference')
    return probabilities, loss_sum / valid_count


def score(probabilities, row, thresholds, core, path):
    p = expand_probabilities(probabilities, len(row['labels']))
    context = np.repeat(row['context_end'], 2)[:len(p)]
    np.savez_compressed(path, probabilities=p, probabilities_20ms=probabilities, required_source_context_end=context)
    results = []
    for threshold in thresholds:
        gain = render_gain(len(p) * 160, decisions(renderer_probabilities(p), (np.arange(len(p)) + 1) * .01, threshold), core)
        results.append({'threshold': threshold, **assess(gain, row['labels'], row['source']['events'], row['normal'], row['uncertain'])})
    return {'scope': 'Offline counterfactual immediate availability; NOT streaming',
            'session': row['source']['session'], 'predictions': str(path), 'predictions_sha256': digest(path),
            'threshold_results': results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--training-sources', type=Path, required=True)
    parser.add_argument('--arm', choices=('head_only', 'tail_two'), required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    training_sources = json.loads(args.training_sources.read_text())
    output = Path(plan['training_output']) / args.arm
    if output.exists():
        parser.error('Arm output exists; preserve earlier work')
    for path, expected in {**plan['source_sha256'], **training_sources['source_sha256']}.items():
        if digest(path) != expected:
            raise ValueError(f'Planned source changed: {path}')
    cache_path = Path(plan['prefix_output']) / 'features.json'
    cache = json.loads(cache_path.read_text())
    for key in ('author_tail', 'config'):
        if digest(cache[key]) != cache[key + '_sha256']:
            raise ValueError('Cached model initializer changed')
    manifest, rows = load_rows(plan, cache)
    train, development = rows['train'], rows['development'][0]
    config = plan['training']
    eligible = eligible_windows(train, config)
    samples = np.random.default_rng(config['seed']).integers(
        len(eligible), size=(config['max_epochs'], config['steps_per_epoch'], config['batch_windows']))
    torch.set_num_threads(2)
    torch.manual_seed(config['seed'])
    model_config = Wav2Vec2BertConfig.from_json_file(cache['config'])
    model_config._attn_implementation = 'eager'
    tail = FilledPauseTail(model_config, plan['tail_layers'])
    tail.load_state_dict(torch.load(cache['author_tail'], weights_only=True), strict=True)
    adapt_encoder = args.arm == 'tail_two'
    tail.enable_adaptation(adapt_encoder)
    tail.to(plan['device'])
    parameters = [p for p in tail.parameters() if p.requires_grad]
    groups = [{'params': tail.classifier.parameters(), 'lr': config['head_lr'], 'base_lr': config['head_lr']}]
    if adapt_encoder:
        groups.append({'params': tail.layers.parameters(), 'lr': config['encoder_lr'], 'base_lr': config['encoder_lr']})
    optimizer = torch.optim.AdamW(groups, weight_decay=config['weight_decay'])
    core = load_core(Path(plan['core']))
    output.mkdir(parents=True)
    np.save(output / 'samples.npy', samples)
    (output / 'eligible-windows.json').write_text(json.dumps(eligible) + '\n')
    source_dir = output / 'source'
    source_dir.mkdir()
    for name in ('finetune_filledpause_tail.py', 'filledpause_tail.py', 'adapt_filledpause_head.py',
                 'native_render.py', 'evaluate_pretrained_checkpoints.py', 'pretrained_features.py'):
        (source_dir / name).write_bytes(Path(__file__).with_name(name).read_bytes())
    initial, initial_loss = infer_row(tail, development, adapt_encoder, plan['device'])
    np.testing.assert_allclose(initial, development['author_probabilities'], atol=2e-6, rtol=2e-5)
    baseline = score(initial, development, plan['thresholds'], core, output / 'development-epoch-0.npz')
    audit = json.loads(Path(plan['label_audit_report']).read_text())
    reference = [{'threshold': c['threshold'], **c['after']} for c in audit['threshold_comparisons']]
    if baseline['threshold_results'] != reference:
        raise ValueError('Epoch-zero native gains differ from the v4 author reference; stop before updates')
    candidates = [{'epoch': 0, 'development_loss': initial_loss, 'report': baseline,
                   'checkpoint': cache['author_tail'], 'checkpoint_sha256': cache['author_tail_sha256'], 'checkpoint_kind': 'full_tail'}]
    history, sampled_counts = [], np.zeros(2, dtype=np.int64)
    started = time.perf_counter()
    for epoch in range(1, config['max_epochs'] + 1):
        losses = []
        for step_in_epoch, choices in enumerate(samples[epoch - 1]):
            step = (epoch - 1) * config['steps_per_epoch'] + step_in_epoch
            factor = learning_rate_factor(step, config)
            for group in optimizer.param_groups:
                group['lr'] = group['base_lr'] * factor
            xs, ys = batch(train, eligible, choices, adapt_encoder)
            sampled_counts += np.bincount(ys[ys >= 0], minlength=2)
            x, y = torch.from_numpy(xs).to(plan['device']), torch.from_numpy(ys).to(plan['device'])
            optimizer.zero_grad(set_to_none=True)
            if adapt_encoder:
                logits = tail(x)[:, config['context_frames']:config['context_frames'] + config['central_frames']]
            else:
                logits = tail.classifier(x)
            loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), y, ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, config['gradient_clip'], error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
            if (step_in_epoch + 1) % 25 == 0:
                print(json.dumps({'arm': args.arm, 'epoch': epoch, 'step': step + 1,
                                  'train_loss': float(np.mean(losses)), 'elapsed_seconds': time.perf_counter() - started}), flush=True)
        probabilities, dev_loss = infer_row(tail, development, adapt_encoder, plan['device'])
        checkpoint = output / f'epoch-{epoch}.pt'
        state = tail.state_dict() if adapt_encoder else tail.classifier.state_dict()
        torch.save({k: v.detach().cpu() for k, v in state.items()}, checkpoint)
        metrics = score(probabilities, development, plan['thresholds'], core, output / f'development-epoch-{epoch}.npz')
        candidate = {'epoch': epoch, 'development_loss': dev_loss, 'report': metrics,
                     'checkpoint': str(checkpoint), 'checkpoint_sha256': digest(checkpoint),
                     'checkpoint_kind': 'full_tail' if adapt_encoder else 'classifier_only'}
        candidates.append(candidate)
        record = {'epoch': epoch, 'train_loss': float(np.mean(losses)), 'development_loss': dev_loss,
                  'learning_rates': [group['lr'] for group in optimizer.param_groups],
                  'elapsed_seconds': time.perf_counter() - started}
        history.append(record)
        (output / f'epoch-{epoch}.json').write_text(json.dumps({'history': record, 'candidate': candidate}, indent=2) + '\n')
        print(json.dumps({**record, 'arm': args.arm, 'maximum_clean_events': max(r['provisionally_clean_effective_events'] for r in metrics['threshold_results'])}), flush=True)
    sources = {**plan['source_sha256'], **training_sources['source_sha256'],
               str(args.plan): digest(args.plan), str(args.training_sources): digest(args.training_sources),
               str(cache_path): digest(cache_path), cache['author_tail']: cache['author_tail_sha256'], cache['config']: cache['config_sha256'],
               str(output / 'samples.npy'): digest(output / 'samples.npy'),
               str(output / 'eligible-windows.json'): digest(output / 'eligible-windows.json'),
               **{str(p): digest(p) for p in source_dir.iterdir()}}
    result = {'scope': plan['scope'], 'arm': args.arm, 'plan': plan,
              'trainable_parameters': sum(p.numel() for p in parameters), 'eligible_training_windows': len(eligible),
              'sampling_sha256': hashlib.sha256(samples.astype('<i8').tobytes()).hexdigest(),
              'sampled_target_counts_20ms': sampled_counts.tolist(), 'initial_development_loss': initial_loss,
              'initial_v4_author_scores_exact': True, 'history': history, 'stop_reason': 'fixed_maximum_epochs',
              'candidates': candidates, **summarize(candidates, plan['minimum_coverage'], plan['maximum_normal_runs_per_hour']),
              'source_sha256': sources, 'data_license': manifest['license'], 'data_attribution': manifest['attribution'],
              'pilot_evaluated': False, 'human_labels_verified': False, 'chinese_quality_verified': False,
              'streaming_verified': False, 'model_enabled': False, 'mvp_acceptance_verified': False}
    (output / 'report.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
