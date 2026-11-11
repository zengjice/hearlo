"""Train fixed encoder-projection heads and score with recorded streaming arrival times."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from evaluate_pretrained_checkpoints import summarize
from native_render import assess, decisions, load_core, render_gain
from native_stream_head import NativeStreamHead, expand_for_render, subframe_targets


def digest(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def verify_sources(sources):
    for path, expected in sources.items():
        if digest(path) != expected:
            raise ValueError(f'Frozen input changed: {path}')


def load_row(source, dataset_path, features_path, frame_count, available):
    label_path = dataset_path.parent / source['features_file']
    if digest(label_path) != source['features_sha256']:
        raise ValueError('Label file differs from the planned dataset')
    with np.load(label_path) as labels:
        row = {'source': source, 'labels': labels['labels'], 'normal': labels['normal_mask'],
               'uncertain': labels['uncertain_mask']}
    if features_path.stat().st_size != frame_count * 640 * 4:
        raise ValueError('Projection file size differs from the frame grid')
    row['features'] = np.memmap(features_path, dtype=np.float32, mode='r', shape=(frame_count, 640))
    row['targets'] = subframe_targets(row['labels'], row['normal'], row['uncertain'], frame_count)
    row['available_at'] = available
    if len(available) != frame_count or not np.isfinite(available).all() or np.any(np.diff(available) < 0):
        raise ValueError('Invalid native encoder availability')
    return row


def load_rows(plan, cache_path):
    dataset_path = Path(plan['data']['dataset'])
    dataset = json.loads(dataset_path.read_text())
    sources = {s['session']: s for s in dataset['sessions']}
    cache = json.loads(cache_path.read_text())
    if not cache['complete'] or [s['session'] for s in cache['sessions']] != plan['data']['train']:
        raise ValueError('All eight planned training sessions must finish before training')
    train = []
    for record in cache['sessions']:
        verify_sources(record['files'])
        source = sources[record['session']]
        if source['split'] != 'train' or record['audio_sha256'] != source['sha256']:
            raise ValueError('Cache source or split does not match training data')
        directory = Path('.cache/nemotron-stream-head-v1') / source['session']
        with np.load(directory / 'timing.npz') as timing:
            available = timing['available_at']
        train.append(load_row(source, dataset_path, directory / 'features.f32', record['frames'], available))

    research = Path('build/research/nemotron-encoder-v1')
    timing_report = json.loads((research / 'timing-gate.json').read_text())
    verify_sources(timing_report['source_and_output_sha256'])
    records = [json.loads(line) for line in (research / 'development/stdout.jsonl').read_text().splitlines()]
    steps = {r['captured_ms']: r for r in records if r['event'] == 'step'}
    frames = [r for r in records if r['event'] == 'frame']
    if [f['frame_index'] for f in frames] != list(range(len(frames))):
        raise ValueError('Development projections have missing or reordered frames')
    available = np.array([steps[f['captured_ms']]['available_ms'] / 1000 for f in frames])
    source = sources[plan['data']['development']]
    if source['split'] != 'development':
        raise ValueError('Expected the planned development session')
    training_speakers = {speaker for row in train for speaker in row['source']['speakers']}
    if training_speakers.intersection(source['speakers']):
        raise ValueError('Training and development speakers overlap')
    development = load_row(source, dataset_path, research / 'development/features.f32', len(frames), available)
    return train, development


def training_pool(rows):
    features, targets, origins = [], [], []
    for row in rows:
        if row['source']['split'] != 'train':
            raise ValueError('Normalization and optimizer pool may only use training rows')
        eligible = np.flatnonzero(np.any(row['targets'] != -100, axis=1))
        features.append(np.asarray(row['features'][eligible]))
        targets.append(row['targets'][eligible])
        origins.append({'session': row['source']['session'], 'frames': eligible.tolist()})
    x, y = np.concatenate(features), np.concatenate(targets)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError('No finite labeled training projections')
    mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = np.maximum(x.std(axis=0, dtype=np.float64), 1e-4).astype(np.float32)
    return x, y, mean, std, origins


def learning_rate_factor(step, total_steps):
    return .1 + .9 * .5 * (1 + math.cos(math.pi * step / max(1, total_steps - 1)))


def infer(head, features, targets, batch_size=4096):
    head.eval()
    probabilities = np.empty((*targets.shape, 2), dtype=np.float32)
    loss_sum, count = 0., 0
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            x, y = features[start:start + batch_size], targets[start:start + batch_size]
            logits = head(x)
            probabilities[start:start + len(x)] = logits.softmax(-1).cpu().numpy()
            valid = int((y != -100).sum().item())
            if valid:
                loss_sum += torch.nn.functional.cross_entropy(logits.reshape(-1, 2), y.reshape(-1),
                    ignore_index=-100, reduction='sum').item()
                count += valid
    if not count or not np.isfinite(probabilities).all():
        raise ValueError('No finite labeled development inference')
    return probabilities, loss_sum / count


def score(probabilities, row, evaluation, core, output):
    expanded, ready = expand_for_render(probabilities, row['available_at'], len(row['labels']),
                                        evaluation['primary_extra_head_ipc_ms'])
    np.savez_compressed(output, probabilities=probabilities, step_available_at=row['available_at'])
    results = []
    for threshold in evaluation['thresholds']:
        spans = decisions(expanded, ready, threshold)
        gain = render_gain(len(expanded) * 160, spans, core, delay_ms=evaluation['buffer_ms'])
        results.append({'threshold': threshold, 'gain_sha256': hashlib.sha256(gain.tobytes()).hexdigest(),
                        **assess(gain, row['labels'], row['source']['events'], row['normal'], row['uncertain'])})
    return {'scope': 'Native streaming encoder arrival plus reserved 5ms; head/IPC and physical output not measured.',
            'session': row['source']['session'], 'predictions': str(output), 'predictions_sha256': digest(output),
            'threshold_results': results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--sources', type=Path, required=True)
    parser.add_argument('--arm', choices=('linear', 'mlp128'), required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    frozen = json.loads(args.sources.read_text())
    if digest(args.plan) != frozen['plan_sha256']:
        raise ValueError('Training plan changed after source freeze')
    verify_sources(plan['source_sha256'])
    verify_sources(frozen['source_sha256'])
    cache_path = args.plan.parent / 'cache-manifest.json'
    if digest(cache_path) != frozen['cache_manifest_sha256']:
        raise ValueError('Training cache changed after source freeze')
    cache = json.loads(cache_path.read_text())
    if cache['plan_sha256'] != digest(args.plan) or cache['probe_sha256'] != digest(plan['encoder']['probe']):
        raise ValueError('Cache was produced with a different plan or encoder probe')
    output = Path('build/models/nemotron-stream-head-v1') / args.arm
    if output.exists():
        parser.error('Arm output exists; preserve historical experiments')
    if not torch.backends.mps.is_available():
        raise ValueError('The fixed experiment requires MPS')
    train, development = load_rows(plan, cache_path)
    x, y, mean, std, origins = training_pool(train)
    config = plan['training']
    rng = np.random.default_rng(config['seed'])
    permutations = np.stack([rng.permutation(len(x)) for _ in range(config['epochs'])])
    torch.set_num_threads(2)
    torch.manual_seed(config['seed'])
    device = torch.device('mps')
    head = NativeStreamHead(mean, std, args.arm).to(device)
    train_x, train_y = torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)
    dev_x = torch.from_numpy(np.array(development['features'], copy=True)).to(device)
    dev_y = torch.from_numpy(development['targets']).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    core = load_core(Path(plan['evaluation']['gain_core']))
    output.mkdir(parents=True)
    np.save(output / 'permutations.npy', permutations)
    np.savez(output / 'normalization.npz', mean=mean, std=std)
    (output / 'training-origins.json').write_text(json.dumps(origins) + '\n')
    source_dir = output / 'source'
    source_dir.mkdir()
    for path in frozen['source_sha256']:
        source = Path(path)
        if source.suffix == '.py':
            (source_dir / source.name).write_bytes(source.read_bytes())
    batch_size = config['batch_size']
    total_steps = config['epochs'] * math.ceil(len(x) / batch_size)
    started, step, history, candidates = time.monotonic(), 0, [], []
    for epoch in plan['evaluation']['checkpoints']:
        train_loss = None
        epoch_start = time.monotonic()
        if epoch:
            head.train()
            loss_sum, valid_count = 0., 0
            order = permutations[epoch - 1]
            for offset in range(0, len(order), batch_size):
                ids = torch.from_numpy(order[offset:offset + batch_size]).to(device)
                targets = train_y.index_select(0, ids)
                optimizer.param_groups[0]['lr'] = config['learning_rate'] * learning_rate_factor(step, total_steps)
                optimizer.zero_grad(set_to_none=True)
                logits = head(train_x.index_select(0, ids))
                loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 2), targets.reshape(-1), ignore_index=-100)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), config['gradient_clip'], error_if_nonfinite=True)
                optimizer.step()
                valid = int((targets != -100).sum().item())
                loss_sum += loss.item() * valid
                valid_count += valid
                step += 1
            train_loss = loss_sum / valid_count
        train_seconds = time.monotonic() - epoch_start
        probabilities, dev_loss = infer(head, dev_x, dev_y)
        checkpoint = output / f'epoch-{epoch}.pt'
        torch.save({'head': {k: v.detach().cpu() for k, v in head.state_dict().items()},
                    'kind': args.arm, 'epoch': epoch, 'plan_sha256': digest(args.plan)}, checkpoint)
        record = {'epoch': epoch, 'training_loss': train_loss, 'development_loss': dev_loss,
                  'training_seconds': train_seconds, 'optimizer_steps': step,
                  'checkpoint': str(checkpoint), 'checkpoint_sha256': digest(checkpoint)}
        history.append(record)
        report = score(probabilities, development, plan['evaluation'], core, output / f'development-epoch-{epoch}.npz')
        candidate = {**record, 'report': report}
        candidates.append(candidate)
        (output / f'epoch-{epoch}.json').write_text(json.dumps(candidate, indent=2) + '\n')
        (output / 'progress.json').write_text(json.dumps({'history': history, 'complete': False}, indent=2) + '\n')
        best = max(r['provisionally_clean_effective_events'] for r in report['threshold_results'])
        print(json.dumps({'arm': args.arm, 'epoch': epoch, 'development_loss': dev_loss,
                          'max_clean_events': best, 'elapsed_seconds': time.monotonic() - started}), flush=True)
    if step != total_steps:
        raise ValueError('Fixed optimizer budget was not completed')
    summary = summarize(candidates, .7, 1.)
    result = {'scope': 'Frozen causal streaming projection heads; English weak-label development diagnostics. Native encoder timing plus 5ms reserved, not an integrated latency measurement.',
              'plan': plan, 'arm': args.arm, 'parameter_count': sum(p.numel() for p in head.parameters()),
              'training_frames': len(x), 'target_counts': np.bincount(y[y >= 0], minlength=2).tolist(),
              'optimizer_steps': step, 'history': history, 'candidates': candidates, **summary,
              'elapsed_seconds': time.monotonic() - started,
              'runtime': {'torch': torch.__version__, 'numpy': np.__version__, 'device': str(device),
                          'torch_threads': torch.get_num_threads()},
              'source_manifest_sha256': digest(args.sources), 'permutations_sha256': digest(output / 'permutations.npy'),
              'normalization_sha256': digest(output / 'normalization.npz'), 'origins_sha256': digest(output / 'training-origins.json'),
              'pilot_evaluated': False, 'model_enabled': False, 'physical_latency_verified': False,
              'human_quality_verified': False, 'mvp_acceptance_verified': False}
    (output / 'report.json').write_text(json.dumps(result, indent=2) + '\n')
    (output / 'progress.json').write_text(json.dumps({'history': history, 'complete': True,
        'report_sha256': digest(output / 'report.json')}, indent=2) + '\n')
    print(json.dumps({'arm': args.arm, 'complete': True, 'jointly_eligible_count': summary['jointly_eligible_count'],
                      'selected': summary['selected']}), flush=True)


if __name__ == '__main__':
    main()
