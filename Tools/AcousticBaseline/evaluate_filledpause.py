#!/usr/bin/env python3
"""Offline transfer test of an author's supervised binary filled-pause model."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import time

import numpy as np
import torch
from transformers import AutoFeatureExtractor, Wav2Vec2BertForAudioFrameClassification

from native_render import assess, decisions, load_core, render_gain
from pretrained_features import expand_probabilities, read_audio, windows

RATE = 16000
STRIDE = 320
EXTRA = 240


def digest(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def input_window(audio, left, right):
    # Each output stacks two 25ms fbank windows, 10ms apart: 35ms support.
    length = (right - left) * STRIDE + EXTRA
    segment = audio[left * STRIDE:left * STRIDE + length]
    return np.pad(segment, (0, length - len(segment)))


def renderer_probabilities(binary):
    if binary.ndim != 2 or binary.shape[1] != 2:
        raise ValueError('Expected author classes: non-filler, filler')
    # Slot 1 is unused; slot 2 is aggregate filler, without inventing a subtype.
    return np.column_stack((binary[:, 0], np.zeros(len(binary), dtype=binary.dtype), binary[:, 1]))


def load_model(path, device):
    resource = json.loads((path / 'resource.json').read_text())
    for name, source in resource['files'].items():
        if digest(path / name) != source['sha256']:
            raise ValueError(f'Model resource changed: {name}')
    model, info = Wav2Vec2BertForAudioFrameClassification.from_pretrained(
        path, local_files_only=True, weights_only=True, output_loading_info=True,
        attn_implementation='eager')
    if any(info.get(key) for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
        raise ValueError(f'Incomplete model loading: {info}')
    if model.config.num_labels != 2 or model.config.add_adapter:
        raise ValueError('Expected binary frame classifier without temporal adapter')
    model.eval().requires_grad_(False)
    processor = AutoFeatureExtractor.from_pretrained(path, local_files_only=True)
    if (processor.sampling_rate, processor.stride, processor.num_mel_bins) != (RATE, 2, 80):
        raise ValueError('Unexpected author feature geometry')
    return model.to(device), processor, resource


def infer(model, processor, segment, frames, device):
    inputs = processor(segment, sampling_rate=RATE, return_tensors='pt')
    if inputs.input_features.shape != (1, frames, 160) or not inputs.attention_mask.all():
        raise ValueError('Feature count or padding mask differs from planned time grid')
    with torch.inference_mode():
        probabilities = model(**inputs.to(device)).logits[0].softmax(-1).cpu().numpy()
    if probabilities.shape != (frames, 2) or not np.isfinite(probabilities).all():
        raise ValueError('Invalid author prediction')
    return probabilities


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists; preserve the previous experiment')
    plan = json.loads(args.plan.read_text())
    for name, expected in plan['source_sha256'].items():
        if digest(name) != expected:
            raise ValueError(f'Planned source changed: {name}')
    manifest = json.loads(Path(plan['dataset']).read_text())
    row = next(r for r in manifest['sessions'] if r['session'] == plan['session'])
    if row['split'] != 'development':
        raise ValueError('This experiment only evaluates development')
    audio_path = Path(plan['audio'])
    label_path = Path(plan['dataset']).parent / row['features_file']
    if digest(audio_path) != row['sha256'] or digest(label_path) != row['features_sha256']:
        raise ValueError('Audio or labels differ from dataset')
    audio = read_audio(audio_path)
    with np.load(label_path) as source:
        labels, normal, uncertain = source['labels'], source['normal_mask'], source['uncertain_mask']
    device = plan['device']
    torch.set_num_threads(2)
    model, processor, resource = load_model(Path(plan['model_path']), device)
    if resource['revision'] != plan['revision']:
        raise ValueError('Model revision differs from plan')
    args.output.mkdir(parents=True)
    source_dir = args.output / 'source'
    source_dir.mkdir()
    for name in ('evaluate_filledpause.py', 'pretrained_features.py', 'native_render.py', 'features.py'):
        (source_dir / name).write_bytes(Path(__file__).with_name(name).read_bytes())
    frame_count = (len(labels) + 1) // 2
    p20 = np.empty((frame_count, 2), dtype=np.float32)
    context = np.empty(frame_count, dtype=np.float64)
    work = []
    for index, (start, end, left, right) in enumerate(windows(frame_count)):
        before = time.perf_counter()
        probabilities = infer(model, processor, input_window(audio, left, right), right - left, device)
        p20[start:end] = probabilities[start - left:end - left]
        context[start:end] = min(len(audio), right * STRIDE + EXTRA) / RATE
        work.append(time.perf_counter() - before)
        if index % 25 == 0:
            print(json.dumps({'source_seconds': end * .02, 'work_seconds': sum(work)}), flush=True)
    p = expand_probabilities(p20, len(labels))
    source_end = np.repeat(context, 2)[:len(labels)]
    ready = (np.arange(len(labels)) + 1) * .01
    prediction_path = args.output / 'predictions.npz'
    np.savez_compressed(prediction_path, probabilities=p, probabilities_20ms=p20,
                        required_source_context_end=source_end)
    core = load_core(Path(plan['core']))
    results = []
    for threshold in plan['thresholds']:
        spans = decisions(renderer_probabilities(p), ready, threshold)
        gain = render_gain(len(labels) * 160, spans, core)
        score = {'threshold': threshold, **assess(gain, labels, row['events'], normal, uncertain)}
        results.append(score)
        print(json.dumps({k: score[k] for k in ('threshold', 'events_with_half_attenuated',
                         'provisionally_clean_effective_events', 'normal_speech_overlap_runs_per_hour')}), flush=True)
    eligible = [r for r in results if r['provisional_long_event_coverage'] >= plan['minimum_coverage']
                and r['normal_speech_overlap_runs_per_hour'] <= plan['maximum_normal_runs_per_hour']]
    selected = max(eligible, key=lambda r: (r['provisional_long_event_coverage'],
                   -r['normal_speech_attenuated_seconds'], r['threshold']))['threshold'] if eligible else None
    known = (labels == 0) | (labels >= 2)
    truth = (labels[known] >= 2).astype(int)
    confusion = np.bincount(truth * 2 + p[known].argmax(1), minlength=4).reshape(2, 2)
    report = {
        'scope': 'OFFLINE unmodified supervised model transfer; counterfactual immediate frame availability, NOT live',
        'plan': plan, 'resource': resource, 'session': row['session'],
        'predictions': str(prediction_path), 'predictions_sha256': digest(prediction_path),
        'parameter_count': sum(p.numel() for p in model.parameters()),
        'binary_frame_confusion_normal_filler': confusion.tolist(),
        'uncertain_and_ignored_frames_excluded_from_confusion': int((~known).sum()),
        'threshold_results': results, 'jointly_eligible_count': len(eligible), 'selected_threshold': selected,
        'required_source_lookahead_ms_min_p50_p95_max': (np.percentile(source_end - ready, [0, 50, 95, 100]) * 1000).tolist(),
        'work_seconds': sum(work), 'chunk_work_ms_p50_p95_max': (np.percentile(work, [50, 95, 100]) * 1000).tolist(),
        'source_sha256': {**plan['source_sha256'], str(args.plan): digest(args.plan),
                          **{str(p): digest(p) for p in source_dir.iterdir()}},
        'versions': {name: version(name) for name in ('torch', 'transformers', 'numpy', 'safetensors')},
        'data_license': manifest['license'], 'data_attribution': manifest['attribution'],
        'pilot_evaluated': False, 'human_labels_verified': False, 'chinese_quality_verified': False,
        'streaming_verified': False, 'model_enabled': False, 'mvp_acceptance_verified': False,
    }
    (args.output / 'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
