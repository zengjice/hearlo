"""Cache full frozen-prefix windows while reproducing the author's predictions."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from evaluate_filledpause import digest, input_window, load_model
from filledpause_tail import FilledPauseTail
from pretrained_features import read_audio, windows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    output = Path(plan['prefix_output'])
    if output.exists():
        parser.error('Prefix output exists; preserve earlier work')
    for name, expected in plan['source_sha256'].items():
        if digest(name) != expected:
            raise ValueError(f'Planned source changed: {name}')
    manifest = json.loads(Path(plan['dataset']).read_text())
    old = json.loads(Path(plan['author_features']).read_text())
    rows = {r['session']: r for r in manifest['sessions']}
    references = {r['session']: r for r in old['sessions']}
    if set(plan['sessions']) != set(rows) or any(r['split'] not in ('train', 'development') for r in rows.values()):
        raise ValueError('Require exactly the fixed training/development sessions')
    torch.set_num_threads(2)
    model, processor, resource = load_model(Path(plan['model_path']), plan['device'])
    if resource != old['resource'] or resource['revision'] != plan['revision']:
        raise ValueError('Author resource differs from the reference')
    tail = FilledPauseTail(model.config, plan['tail_layers'])
    tail.copy_from_author(model)
    tail.to(plan['device']).eval().requires_grad_(False)
    output.mkdir(parents=True)
    config_path = output / 'config.json'
    config_path.write_text(model.config.to_json_string())
    tail_path = output / 'author-tail.pt'
    torch.save({k: v.detach().cpu() for k, v in tail.state_dict().items()}, tail_path)
    captured = []
    hook = model.wav2vec2_bert.encoder.layers[-plan['tail_layers']].register_forward_pre_hook(
        lambda module, inputs: captured.append(inputs[0].detach().clone()))
    records = []
    try:
        for session in plan['sessions']:
            row, reference = rows[session], references[session]
            label_path = Path(plan['dataset']).parent / row['features_file']
            audio_path = Path(plan['audio_directory']) / f'{session}.Mix-Headset.wav'
            for path, expected in [(label_path, row['features_sha256']), (audio_path, row['sha256']),
                                   (reference['features'], reference['features_sha256']),
                                   (reference['author_predictions'], reference['author_predictions_sha256'])]:
                if digest(path) != expected:
                    raise ValueError(f'Session source changed: {path}')
            audio = read_audio(audio_path)
            with np.load(label_path) as labels:
                count = (len(labels['labels']) + 1) // 2
            frozen = np.load(reference['features'], mmap_mode='r')
            with np.load(reference['author_predictions']) as source:
                author_probabilities = source['probabilities']
                source_context = source['context_end']
            geometry = list(windows(count))
            total = sum(right - left for start, end, left, right in geometry)
            path = output / f'{session}-prefix.npy'
            cache = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=(total, 1024))
            offset, elapsed, maximum_error = 0, 0.0, 0.0
            entries = []
            for index, (start, end, left, right) in enumerate(geometry):
                before = time.perf_counter()
                inputs = processor(input_window(audio, left, right), sampling_rate=16000, return_tensors='pt')
                if inputs.input_features.shape != (1, right - left, 160) or not inputs.attention_mask.all():
                    raise ValueError('Feature grid differs from the cached full-context geometry')
                captured.clear()
                with torch.inference_mode():
                    hidden = model.wav2vec2_bert(**inputs.to(plan['device'])).last_hidden_state
                    actual = model.classifier(hidden).softmax(-1)[0].cpu().numpy()
                    split = tail(captured[0]).softmax(-1)[0].cpu().numpy()
                    central = hidden[0, start - left:end - left].cpu().numpy()
                    prefix = captured[0][0].cpu().numpy()
                np.testing.assert_array_equal(central, frozen[start:end])
                np.testing.assert_array_equal(actual[start - left:end - left], author_probabilities[start:end])
                np.testing.assert_allclose(split, actual, atol=2e-6, rtol=2e-5)
                maximum_error = max(maximum_error, float(np.abs(split - actual).max()))
                context = min(len(audio), right * 320 + 240) / 16000
                np.testing.assert_array_equal(source_context[start:end], np.full(end - start, context))
                if prefix.shape != (right - left, 1024) or not np.isfinite(prefix).all():
                    raise ValueError('Invalid prefix features')
                cache[offset:offset + right - left] = prefix
                entries.append({'start': start, 'end': end, 'left': left, 'right': right, 'offset': offset,
                                'complete_source': right * 320 + 240 <= len(audio)})
                offset += right - left
                elapsed += time.perf_counter() - before
                if index % 100 == 0:
                    print(json.dumps({'session': session, 'windows': index + 1,
                                      'source_seconds': end * .02, 'work_seconds': elapsed}), flush=True)
            cache.flush()
            del cache, frozen
            record = {'session': session, 'split': row['split'], 'features': str(path), 'features_sha256': digest(path),
                      'windows': entries, 'cached_context_frames': total, 'central_frames': count,
                      'author_features': reference['features'], 'author_features_sha256': reference['features_sha256'],
                      'author_predictions': reference['author_predictions'],
                      'author_predictions_sha256': reference['author_predictions_sha256'],
                      'label_path': str(label_path), 'label_sha256': row['features_sha256'],
                      'author_features_probabilities_context_exact': True,
                      'split_probability_max_difference': maximum_error, 'work_seconds': elapsed}
            records.append(record)
            (output / f'{session}.json').write_text(json.dumps(record, indent=2) + '\n')
            print(json.dumps({'completed': session, 'work_seconds': elapsed, 'split_max_error': maximum_error}), flush=True)
    finally:
        hook.remove()
    result = {'scope': 'Frozen first 22 layers; complete offline windows, not causal features',
              'plan': plan, 'resource': resource, 'sessions': records,
              'author_tail': str(tail_path), 'author_tail_sha256': digest(tail_path),
              'config': str(config_path), 'config_sha256': digest(config_path),
              'source_sha256': {**plan['source_sha256'], str(args.plan): digest(args.plan)},
              'pilot_evaluated': False, 'model_enabled': False, 'mvp_acceptance_verified': False}
    (output / 'features.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
