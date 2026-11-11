"""Fixed-data acoustic experiments with explicitly charged right context."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from causal_context_fusion import CausalContextFusion, action_targets
from model import CONTEXT
from native_render import assess, decisions, load_core, render_gain


def digest(path):
    with open(path, 'rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def array_digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def load_data(plan):
    path = Path(plan['expanded_dataset'])
    dataset = json.loads(path.read_text())
    original = json.loads(Path(plan['original_dataset']).read_text())
    side_path = Path(plan['sidecar_manifest'])
    side = json.loads(side_path.read_text())
    assert side['base_dataset_sha256'] == digest(path)
    lookup = {r['session']: r for r in side['sessions']}
    rows, summary = {}, []
    for source in dataset['sessions']:
        assert source['split'] in ('train', 'development')
        file = path.parent / source['features_file']
        semantic = lookup[source['session']]
        mask_file = side_path.parent / semantic['sidecar_file']
        assert digest(file) == source['features_sha256'] == semantic['base_features_sha256']
        assert digest(mask_file) == semantic['sidecar_sha256']
        with np.load(file) as stored, np.load(mask_file) as masks:
            row = {'source': source, 'acoustics': stored['features'], 'labels': stored['labels'],
                   'normal': stored['normal_mask'], 'uncertain': stored['uncertain_mask'],
                   'response_mask': masks['eligible_backchannel_mask'], 'conflict_mask': masks['backchannel_filler_conflict_mask']}
        row['actions'] = action_targets(row['labels'], row['normal'], row['uncertain'])
        conflicts = row['conflict_mask'] & (row['actions'] >= 0)
        if source['split'] == 'train':
            row['actions'][row['conflict_mask']] = -100
        assert row['acoustics'].shape == (len(row['actions']), 40)
        rows[source['session']] = row
        summary.append({'session': source['session'], 'split': source['split'], 'frames': len(row['actions']),
                        'keep_filler_counts': np.bincount(row['actions'][row['actions'] >= 0], minlength=2).tolist(),
                        'ignored_frames': int((row['actions'] < 0).sum()),
                        'conflict_frames_excluded_from_training': int(conflicts.sum()) if source['split'] == 'train' else 0,
                        'target_sha256': array_digest(row['actions']),
                        'eligible_response_frames': int(row['response_mask'].sum())})
    assert [r['session'] for r in dataset['sessions'] if r['split'] == 'train'] == plan['expanded_sessions']
    assert [r['session'] for r in original['sessions'] if r['split'] == 'train'] == plan['original_sessions']
    for old in original['sessions']:
        current = rows[old['session']]['source']
        assert {k: v for k, v in current.items() if k not in ('features_file', 'audio_file')} == {k: v for k, v in old.items() if k != 'features_file'}
    train = {scope: [rows[s] for s in plan[scope + '_sessions']] for scope in ['original', 'expanded']}
    dev = rows[plan['development']]
    assert dev['source']['split'] == 'development' and sum(r['source']['split'] == 'development' for r in rows.values()) == 1
    assert not {s for r in train['expanded'] for s in r['source']['speakers']} & set(dev['source']['speakers'])
    return train, dev, summary


def make_model(plan):
    acoustic = torch.load(plan['acoustic_initializer'], map_location='cpu', weights_only=True)
    model = CausalContextFusion(acoustic, False)
    model.load_state_dict(torch.load(plan['initializer'], map_location='cpu', weights_only=True)['model'])
    return model


def valid_starts(row, chunk, max_lookahead):
    starts = np.arange(CONTEXT - 1, len(row['actions']) - chunk - max_lookahead + 1)
    counts = np.pad(np.cumsum(row['actions'] >= 0), (1, 0))
    starts = starts[(counts[starts + chunk] - counts[starts]) >= chunk // 2]
    if not len(starts):
        raise ValueError('Training session has no eligible crop')
    return starts


def sampling_plan(rows, config, max_lookahead):
    if any(r['source']['split'] != 'train' for r in rows):
        raise ValueError('Sampling may only read training sessions')
    pools = [valid_starts(r, config['chunk'], max_lookahead) for r in rows]
    rng = np.random.default_rng(config['seed'])
    crops = np.empty((config['epochs'], config['steps'], config['batch'], 2), np.int64)
    for index in np.ndindex(crops.shape[:-1]):
        session = int(rng.integers(len(rows)))
        crops[index] = session, pools[session][rng.integers(len(pools[session]))]
    return crops


def batch(rows, crops, chunk, lookahead, device):
    acoustics, targets = [], []
    for index, start in crops:
        row, end = rows[index], start + chunk
        left, right = start + lookahead - CONTEXT + 1, end + lookahead
        if left < 0 or right > len(row['actions']):
            raise ValueError('Crop requires unavailable source audio')
        acoustics.append(row['acoustics'][left:right].T)
        targets.append(row['actions'][start:end])
    x, y = [torch.from_numpy(np.stack(values)).to(device) for values in [acoustics, targets]]
    context = torch.zeros((len(crops), 642, chunk), dtype=x.dtype, device=device)
    return x, context, y


def availability(count, lookahead, processing_ms):
    required = np.arange(count, dtype=np.int64) + lookahead
    observed = required < count
    ready = (required + 1) / 100 + processing_ms / 1000
    ready[~observed] = np.inf
    return required, observed, ready


def infer(model, row, lookahead, device, block=2048):
    model.eval()
    n = len(row['labels'])
    if lookahead < 0 or lookahead >= n:
        raise ValueError('Lookahead must leave observed source frames')
    probabilities = np.zeros((n, 2), np.float32)
    probabilities[:, 0] = 1
    with torch.inference_mode():
        for start in range(0, n - lookahead, block):
            end = min(n - lookahead, start + block)
            left, right = max(0, start + lookahead - CONTEXT + 1), end + lookahead
            x = torch.from_numpy(row['acoustics'][left:right].T.copy())[None].to(device)
            context = torch.zeros((1, 642, end - start), dtype=x.dtype, device=device)
            probabilities[start:end] = model(x, context).softmax(1)[0].T.cpu().numpy()
    valid = row['actions'] >= 0
    if not valid.any() or not np.isfinite(probabilities).all():
        raise ValueError('Require finite predictions and valid development targets')
    loss = float(-np.log(np.maximum(probabilities[valid, row['actions'][valid]].astype(np.float64), 1e-30)).mean())
    return probabilities, loss


def score(probabilities, row, plan, lookahead, output):
    evaluation = plan['evaluation']
    required, observed, ready = availability(len(probabilities), lookahead, evaluation['reserved_frontend_head_ipc_ms'])
    if not np.all(probabilities[~observed] == np.array([1, 0], np.float32)):
        raise ValueError('Unobserved future context must bypass')
    np.savez_compressed(output, probabilities=probabilities, required_source_frame=required,
                        observed_context=observed, available_at=ready)
    expanded = np.zeros((len(probabilities), 3), np.float32)
    expanded[:, 0], expanded[:, 2] = probabilities.T
    core = load_core(Path(evaluation['gain_core']))
    results = []
    response = np.repeat(row['response_mask'], 160)
    for threshold in evaluation['thresholds']:
        gain = render_gain(len(probabilities) * 160, decisions(expanded, ready, threshold), core, delay_ms=evaluation['buffer_ms'])
        results.append({'threshold': threshold, 'gain_sha256': array_digest(gain),
                        'eligible_backchannel_attenuated_seconds': float(np.count_nonzero(response & (gain <= 10 ** (-6 / 20))) / 16000),
                        **assess(gain, row['labels'], row['source']['events'], row['normal'], row['uncertain'])})
    return {'scope': 'Declared right-context wait plus assumed5ms processing; no measured live latency',
            'predictions': str(output), 'predictions_sha256': digest(output), 'lookahead_ms': lookahead * 10,
            'unobserved_tail_frames': int((~observed).sum()), 'threshold_results': results}
