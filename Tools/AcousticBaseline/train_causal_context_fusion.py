"""Paired acoustic/context research; all timing remains an explicit budget assumption."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from causal_context_fusion import CausalContextFusion, action_targets, context_indices, gather_context
from evaluate_pretrained_checkpoints import summarize
from model import CONTEXT
from native_render import assess, decisions, load_core, render_gain
from train_native_stream_head import digest, learning_rate_factor, load_rows, training_pool, verify_sources


def load_fusion_rows(plan):
    original = json.loads(Path(plan['native_plan']).read_text())
    verify_sources(original['source_sha256'])
    train, dev = load_rows(original, Path(plan['native_cache']))
    state = torch.load(plan['native_normalization'], map_location='cpu', weights_only=True)['head']
    _, _, mean, std, _ = training_pool(train)
    np.testing.assert_array_equal(mean, state['mean'].numpy())
    np.testing.assert_array_equal(std, state['std'].numpy())
    dataset = Path(original['data']['dataset']).parent
    for row in train + [dev]:
        with np.load(dataset / row['source']['features_file']) as saved:
            row['acoustics'] = saved['features']
        if row['acoustics'].shape != (len(row['labels']), 40):
            raise ValueError('Acoustic and label time grids disagree')
        row['native'] = (np.asarray(row['features']) - mean) / std
        row['decision_at'] = (np.arange(len(row['labels'])) + 1) / 100
        row['context_indices'] = context_indices(row['available_at'], row['decision_at'])
        row['actions'] = action_targets(row['labels'], row['normal'], row['uncertain'])
    return train, dev


def sampling_plan(rows, config):
    if any(r['source']['split'] != 'train' for r in rows):
        raise ValueError('Sampling may only use training sessions')
    rng = np.random.default_rng(config['seed'])
    crops = np.empty((config['epochs'], config['steps'], config['batch'], 2), dtype=np.int64)
    chunk = config['chunk']
    for index in np.ndindex(crops.shape[:-1]):
        while True:
            i = int(rng.integers(len(rows)))
            start = int(rng.integers(CONTEXT - 1, len(rows[i]['actions']) - chunk + 1))
            if np.count_nonzero(rows[i]['actions'][start:start + chunk] >= 0) >= chunk // 2:
                crops[index] = i, start
                break
    return crops


def batch(rows, crops, chunk, device):
    acoustic, context, targets = [], [], []
    for i, start in crops:
        row, end = rows[i], start + chunk
        acoustic.append(row['acoustics'][start - CONTEXT + 1:end].T)
        context.append(gather_context(row['native'], row['context_indices'][start:end], row['decision_at'][start:end]).T)
        targets.append(row['actions'][start:end])
    return tuple(torch.from_numpy(np.stack(x)).to(device) for x in (acoustic, context, targets))


def infer(model, row, device, block=2048):
    model.eval()
    probabilities = np.empty((len(row['labels']), 2), dtype=np.float32)
    numerator, denominator = 0., 0
    with torch.inference_mode():
        for start in range(0, len(probabilities), block):
            left, end = max(0, start - CONTEXT + 1), min(len(probabilities), start + block)
            x = torch.from_numpy(row['acoustics'][left:end].T.copy())[None].to(device)
            context = gather_context(row['native'], row['context_indices'][start:end], row['decision_at'][start:end])
            c = torch.from_numpy(context.T.copy())[None].to(device)
            y = torch.from_numpy(row['actions'][start:end].copy())[None].to(device)
            logits = model(x, c)
            probabilities[start:end] = logits.softmax(1)[0].T.cpu().numpy()
            valid = int((y != -100).sum().item())
            if valid:
                numerator += float(F.cross_entropy(logits, y, ignore_index=-100, reduction='sum').item())
                denominator += valid
    if not denominator or not np.isfinite(probabilities).all():
        raise ValueError('No finite labeled development predictions')
    return probabilities, numerator / denominator


def score(probabilities, row, plan, output):
    evaluation = plan['evaluation']
    expanded = np.zeros((len(probabilities), 3), dtype=np.float32)
    expanded[:, 0], expanded[:, 2] = probabilities.T
    ready = row['decision_at'] + evaluation['reserved_frontend_head_ipc_ms'] / 1000
    np.savez_compressed(output, probabilities=probabilities, available_at=ready, context_indices=row['context_indices'])
    core, results = load_core(Path(evaluation['gain_core'])), []
    for threshold in evaluation['thresholds']:
        gain = render_gain(len(expanded) * 160, decisions(expanded, ready, threshold), core, delay_ms=100)
        results.append({'threshold': threshold, 'gain_sha256': hashlib.sha256(gain.tobytes()).hexdigest(),
                       **assess(gain, row['labels'], row['source']['events'], row['normal'], row['uncertain'])})
    return {'scope': 'Quality under measured native-context availability and an assumed 5ms current-frame frontend/head/IPC budget; no integrated or physical latency measurement.',
            'predictions': str(output), 'predictions_sha256': digest(output), 'threshold_results': results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--arm', choices=('acoustic', 'fusion'), required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    verify_sources(plan['source_sha256'])
    preflight_path = args.plan.parent / 'preflight.json'
    preflight = json.loads(preflight_path.read_text())
    if preflight['plan_sha256'] != digest(args.plan) or not preflight['passed']:
        raise ValueError('Matching preflight must pass first')
    output = Path(plan['output']) / args.arm
    if output.exists():
        raise ValueError('Preserve existing arm outputs')
    if not torch.backends.mps.is_available():
        raise ValueError('The fixed plan requires MPS')
    train, dev = load_fusion_rows(plan)
    config = plan['training']
    crops = sampling_plan(train, config)
    if hashlib.sha256(crops.tobytes()).hexdigest() != preflight['sampling_sha256']:
        raise ValueError('Training crops differ from the preflight')
    torch.set_num_threads(2)
    torch.manual_seed(config['seed'])
    state = torch.load(plan['acoustic_initializer'], map_location='cpu', weights_only=True)
    model = CausalContextFusion(state, args.arm == 'fusion').to('mps')
    optimizer = torch.optim.AdamW([
        {'params': model.acoustic.parameters(), 'lr': config['acoustic_lr']},
        {'params': model.classifier.parameters(), 'lr': config['head_lr']}], weight_decay=config['weight_decay'])
    output.mkdir(parents=True)
    np.save(output / 'crops.npy', crops)
    source_dir = output / 'source'
    source_dir.mkdir()
    for p in plan['source_sha256']:
        if Path(p).suffix == '.py':
            (source_dir / Path(p).name).write_bytes(Path(p).read_bytes())
    history, candidates, started = [], [], time.monotonic()
    for epoch in range(config['epochs'] + 1):
        if epoch:
            model.train()
            losses = []
            for step, crop in enumerate(crops[epoch - 1]):
                factor = learning_rate_factor((epoch - 1) * config['steps'] + step, config['epochs'] * config['steps'])
                for group, base in zip(optimizer.param_groups, (config['acoustic_lr'], config['head_lr'])):
                    group['lr'] = base * factor
                x, c, y = batch(train, crop, config['chunk'], 'mps')
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(x, c), y, ignore_index=-100)
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite training loss')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip'], error_if_nonfinite=True)
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
            row = {'epoch': epoch, 'training_loss': float(np.mean(losses)), 'elapsed_seconds': time.monotonic() - started}
            history.append(row)
            print(json.dumps({'arm': args.arm, **row}), flush=True)
        if epoch in plan['evaluation']['epochs']:
            probabilities, development_loss = infer(model, dev, 'mps')
            checkpoint = output / f'epoch-{epoch:02d}.pt'
            torch.save({'model': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        'arm': args.arm, 'plan_sha256': digest(args.plan)}, checkpoint)
            native = score(probabilities, dev, plan, output / f'epoch-{epoch:02d}.npz')
            candidate = {'epoch': epoch, 'development_loss': development_loss,
                         'checkpoint': str(checkpoint), 'checkpoint_sha256': digest(checkpoint), 'report': native}
            candidates.append(candidate)
            (output / f'epoch-{epoch:02d}.json').write_text(json.dumps(candidate, indent=2) + '\n')
            print(json.dumps({'arm': args.arm, 'evaluated_epoch': epoch, 'development_loss': development_loss,
                              'maximum_clean': max(r['provisionally_clean_effective_events'] for r in native['threshold_results'])}), flush=True)
        (output / 'progress.json').write_text(json.dumps({'completed_epoch': epoch, 'history': history,
                                                         'evaluated_epochs': [c['epoch'] for c in candidates]}) + '\n')
    summary = summarize(candidates, .7, 1)
    result = {'scope': plan['scope'], 'arm': args.arm, 'plan': plan,
              'parameters': sum(p.numel() for p in model.parameters()), 'history': history,
              'candidates': candidates, 'summary': summary,
              'sampling_sha256': hashlib.sha256(crops.tobytes()).hexdigest(),
              'elapsed_seconds': time.monotonic() - started,
              'source_sha256': {str(args.plan): digest(args.plan), str(preflight_path): digest(preflight_path)},
              'model_enabled': False, 'human_quality_verified': False, 'integrated_latency_verified': False,
              'physical_latency_verified': False, 'mvp_acceptance_verified': False}
    (output / 'report.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'complete': True, 'arm': args.arm, 'jointly_eligible_count': summary['jointly_eligible_count']}), flush=True)


if __name__ == '__main__':
    main()
