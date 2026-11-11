"""Matched binary and keep-subtype heads on frozen offline speech features."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from adapt_filledpause_head import load_rows, paired_action_targets


def pair_mask(mask, all_frames):
    result = np.zeros((len(mask) + 1) // 2, dtype=bool)
    pairs = np.asarray(mask, dtype=bool)[:len(mask) // 2 * 2].reshape(-1, 2)
    result[:len(pairs)] = pairs.all(1) if all_frames else pairs.any(1)
    return result


def training_targets(labels, normal, uncertain, sidecar, rng):
    binary = paired_action_targets(labels)
    conflict = pair_mask(sidecar['backchannel_filler_conflict_mask'], False)
    binary[conflict] = -100
    response_frames = pair_mask(sidecar['eligible_backchannel_mask'], True) & (binary == 0)
    pool = pair_mask((labels == 0) & normal & ~uncertain & ~sidecar['speaker_overlap_mask'], True) & (binary == 0)
    if np.any(response_frames & ~pool):
        raise ValueError('Response subtype must be a subset of the conservative normal pool')
    response = binary.copy()
    response[response_frames] = 2
    selected = rng.choice(np.flatnonzero(pool), size=int(response_frames.sum()), replace=False)
    control = binary.copy()
    control[selected] = 2
    return {'binary': binary, 'response': response, 'random_control': control}, int(pool.sum())


def initial_head(state, arm, response_fraction):
    if arm not in ('binary', 'response', 'random_control') or not 0 < response_fraction < 1:
        raise ValueError('Invalid arm or training keep-subtype fraction')
    if state['weight'].shape[0] != 2:
        raise ValueError('Expected the original binary author head')
    head = torch.nn.Linear(state['weight'].shape[1], 2 if arm == 'binary' else 3)
    if arm == 'binary':
        head.load_state_dict(state, strict=True)
    else:
        with torch.no_grad():
            head.weight.copy_(state['weight'][[0, 1, 0]])
            head.bias.copy_(state['bias'][[0, 1, 0]])
            head.bias[0] += math.log1p(-response_fraction)
            head.bias[2] += math.log(response_fraction)
    return head.eval()


def action_probabilities(probabilities):
    if probabilities.ndim != 2 or probabilities.shape[1] not in (2, 3):
        raise ValueError('Expected binary or three-class probabilities')
    if probabilities.shape[1] == 2:
        return probabilities
    return np.column_stack((probabilities[:, 0] + probabilities[:, 2], probabilities[:, 1]))


def array_digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def load_data(plan):
    from evaluate_filledpause import digest
    cache = json.loads(Path(plan['feature_manifest']).read_text())
    _, rows = load_rows(plan, cache)
    side_path = Path(plan['sidecar_manifest'])
    side = json.loads(side_path.read_text())
    if side['base_dataset_sha256'] != digest(plan['dataset']):
        raise ValueError('Sidecar base dataset differs')
    lookup = {r['session']: r for r in side['sessions']}
    rng = np.random.default_rng(plan['training']['subtype_control_seed'])
    counts = np.zeros(3, dtype=np.int64)
    summary = []
    for split, entries in rows.items():
        for row in entries:
            source = lookup[row['source']['session']]
            path = side_path.parent / source['sidecar_file']
            if source['split'] != split or digest(path) != source['sidecar_sha256']:
                raise ValueError('Sidecar split or digest differs')
            with np.load(path) as data:
                row['sidecar'] = {name: data[name] for name in data.files}
            if any(v.shape != row['labels'].shape for v in row['sidecar'].values()):
                raise ValueError('Sidecar and original time grids differ')
            if split == 'train':
                targets, pool = training_targets(row['labels'], row['normal'], row['uncertain'], row['sidecar'], rng)
                row['arm_targets'] = targets
                valid = targets['binary'] >= 0
                counts += np.bincount(targets['response'][valid], minlength=3)
                summary.append({'session': source['session'], 'eligible_frames': int(valid.sum()),
                                'quarantined_original_valid_pairs': int(((row['targets'] >= 0) & ~valid).sum()),
                                'normal_subtype_pool_frames': pool,
                                'class_counts': {arm: np.bincount(y[y >= 0], minlength=3).tolist() for arm, y in targets.items()},
                                'target_sha256': {arm: array_digest(y.astype('<i8')) for arm, y in targets.items()}})
    train_speakers = {s for r in rows['train'] for s in r['source']['speakers']}
    development_speakers = {s for r in rows['development'] for s in r['source']['speakers']}
    if train_speakers & development_speakers or len(rows['train']) != 8:
        raise ValueError('Unexpected training split or speaker overlap')
    fraction = float(counts[2] / (counts[0] + counts[2]))
    return cache, rows, summary, fraction
