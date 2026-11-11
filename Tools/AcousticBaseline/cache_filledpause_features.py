#!/usr/bin/env python3
"""Cache frozen supervised speech features for a development-only head adaptation."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from evaluate_filledpause import digest, input_window, load_model
from pretrained_features import expand_probabilities, read_audio, windows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', required=True, type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    output = Path(plan['feature_output'])
    if output.exists():
        parser.error('Feature output exists; preserve earlier work')
    for name, expected in plan['source_sha256'].items():
        if digest(name) != expected:
            raise ValueError(f'Planned source changed: {name}')
    manifest = json.loads(Path(plan['dataset']).read_text())
    sources = {r['session']: r for r in manifest['sessions']}
    if not manifest['speaker_disjoint'] or any(sources[s]['split'] == 'pilot' for s in plan['sessions']):
        raise ValueError('Require disjoint training/development sessions; never pilot')
    torch.set_num_threads(2)
    model, processor, resource = load_model(Path(plan['model_path']), plan['device'])
    if resource['revision'] != plan['revision'] or model.config.hidden_size != 1024:
        raise ValueError('Unexpected supervised encoder')
    output.mkdir(parents=True)
    source_dir = output / 'source'
    source_dir.mkdir()
    for name in ('cache_filledpause_features.py', 'evaluate_filledpause.py', 'pretrained_features.py'):
        (source_dir / name).write_bytes(Path(__file__).with_name(name).read_bytes())
    head_path = output / 'author-head.pt'
    torch.save({k: v.detach().cpu() for k, v in model.classifier.state_dict().items()}, head_path)
    reference = json.loads(Path(plan['author_report']).read_text())
    if digest(reference['predictions']) != reference['predictions_sha256']:
        raise ValueError('Original author probabilities changed')
    records = []
    for session in plan['sessions']:
        row = sources[session]
        audio_path = Path(plan['audio_directory']) / f'{session}.Mix-Headset.wav'
        label_path = Path(plan['dataset']).parent / row['features_file']
        if digest(audio_path) != row['sha256'] or digest(label_path) != row['features_sha256']:
            raise ValueError(f'Audio or labels changed: {session}')
        audio = read_audio(audio_path)
        with np.load(label_path) as source:
            original_frames = len(source['labels'])
        count = (original_frames + 1) // 2
        feature_path = output / f'{session}.npy'
        features = np.lib.format.open_memmap(feature_path, mode='w+', dtype=np.float32, shape=(count, 1024))
        probabilities = np.empty((count, 2), dtype=np.float32)
        context = np.empty(count, dtype=np.float64)
        elapsed = 0.0
        for index, (start, end, left, right) in enumerate(windows(count)):
            before = time.perf_counter()
            inputs = processor(input_window(audio, left, right), sampling_rate=16000, return_tensors='pt')
            if inputs.input_features.shape != (1, right - left, 160) or not inputs.attention_mask.all():
                raise ValueError('Unexpected author feature grid')
            with torch.inference_mode():
                hidden = model.wav2vec2_bert(**inputs.to(plan['device'])).last_hidden_state[0]
                p = model.classifier(hidden).softmax(-1).cpu().numpy()
                encoded = hidden.cpu().numpy()
            if encoded.shape != (right - left, 1024) or not np.isfinite(encoded).all():
                raise ValueError('Invalid encoder features')
            features[start:end] = encoded[start - left:end - left]
            probabilities[start:end] = p[start - left:end - left]
            context[start:end] = min(len(audio), right * 320 + 240) / 16000
            elapsed += time.perf_counter() - before
            if index % 100 == 0:
                print(json.dumps({'session': session, 'source_seconds': end * .02,
                                  'work_seconds': elapsed}), flush=True)
        features.flush()
        del features
        prediction_path = output / f'{session}-author.npz'
        np.savez_compressed(prediction_path, probabilities=probabilities, context_end=context)
        original_exact = None
        if row['split'] == 'development':
            if session != reference['session']:
                raise ValueError('Development session differs from author reference')
            with np.load(reference['predictions']) as original:
                np.testing.assert_array_equal(expand_probabilities(probabilities, original_frames), original['probabilities'])
                np.testing.assert_array_equal(np.repeat(context, 2)[:original_frames], original['required_source_context_end'])
            original_exact = True
        record = {'session': session, 'split': row['split'], 'features': str(feature_path),
                  'features_sha256': digest(feature_path), 'author_predictions': str(prediction_path),
                  'author_predictions_sha256': digest(prediction_path), 'frames_20ms': count,
                  'original_frames': original_frames, 'work_seconds': elapsed,
                  'development_author_probabilities_exact': original_exact}
        records.append(record)
        (output / f'{session}.json').write_text(json.dumps(record, indent=2) + '\n')
        print(json.dumps({'completed': session, 'work_seconds': elapsed, 'author_exact': original_exact}), flush=True)
    result = {'scope': 'Frozen noncausal author encoder; training/development features only',
              'plan': plan, 'resource': resource, 'sessions': records, 'author_head': str(head_path),
              'author_head_sha256': digest(head_path), 'source_sha256': {**plan['source_sha256'],
              str(args.plan): digest(args.plan), **{str(p): digest(p) for p in source_dir.iterdir()}},
              'pilot_evaluated': False, 'model_enabled': False, 'mvp_acceptance_verified': False}
    (output / 'features.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
