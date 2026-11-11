#!/usr/bin/env python3
"""Frozen, bidirectional speech features for an offline quality experiment."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import time
import wave

import numpy as np
import torch
from transformers import AutoModel, Wav2Vec2FeatureExtractor

STRIDE = 320
RECEPTIVE = 400
CENTER = 200
CONTEXT = 50
RATE = 16000


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def windows(frame_count):
    for start in range(0, frame_count, CENTER):
        end = min(start + CENTER, frame_count)
        left, right = max(0, start - CONTEXT), min(frame_count, end + CONTEXT)
        yield start, end, left, right


def pair_labels(labels):
    """Exclude ambiguous boundaries instead of silently rounding their labels."""
    result = np.full((len(labels) + 1) // 2, -100, dtype=np.int64)
    pairs = labels[:len(labels) // 2 * 2].reshape(-1, 2)
    agree = pairs[:, 0] == pairs[:, 1]
    result[:len(pairs)][agree] = pairs[agree, 0]
    return result


def expand_probabilities(probabilities, original_frames):
    if len(probabilities) != (original_frames + 1) // 2:
        raise ValueError("Pretrained frame count does not match the source label grid")
    return np.repeat(probabilities, 2, axis=0)[:original_frames]


def load_encoder(path, device):
    resource = json.loads((path / "resource.json").read_text())
    for name, row in resource["files"].items():
        if digest(path / name) != row["sha256"]:
            raise ValueError(f"Pretrained resource changed: {name}")
    net, loading = AutoModel.from_pretrained(path, local_files_only=True, weights_only=True,
                                            output_loading_info=True)
    if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Pretrained parameters were not loaded exactly: {loading}")
    net.eval()
    net.requires_grad_(False)
    stride, receptive = 1, 1
    for kernel, step in zip(net.config.conv_kernel, net.config.conv_stride):
        receptive += (kernel - 1) * stride
        stride *= step
    if (stride, receptive, net.config.hidden_size) != (STRIDE, RECEPTIVE, 768):
        raise ValueError("Unexpected pretrained time grid or feature dimension")
    return net.to(device), Wav2Vec2FeatureExtractor.from_pretrained(path, local_files_only=True), resource


def read_audio(path):
    with wave.open(str(path)) as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("Expected 16kHz mono PCM16")
        return np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").astype(np.float32) / 32768


def input_window(audio, left, right):
    begin = left * STRIDE
    length = (right - left - 1) * STRIDE + RECEPTIVE
    segment = audio[begin:begin + length]
    return np.pad(segment, (0, length - len(segment)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path(".cache/pretrained/distilhubert"))
    parser.add_argument("--data", type=Path, default=Path(".cache/acoustic-expanded-v3"))
    parser.add_argument("--audio", type=Path, default=Path(".cache/baseline"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "mps"], default="mps")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists; preserve the previous experiment")
    torch.set_num_threads(2)
    net, processor, resource = load_encoder(args.model, args.device)
    manifest = json.loads((args.data / "dataset.json").read_text())
    if not manifest["speaker_disjoint"]:
        raise ValueError("A speaker-disjoint dataset is required")
    args.output.mkdir(parents=True)
    records = []
    with torch.inference_mode():
        for row in manifest["sessions"]:
            audio_path = args.audio / f"{row['session']}.Mix-Headset.wav"
            label_path = args.data / row["features_file"]
            if digest(audio_path) != row["sha256"] or digest(label_path) != row["features_sha256"]:
                raise ValueError("Source audio or labels changed")
            audio = read_audio(audio_path)
            with np.load(label_path) as source:
                original_frames = len(source["labels"])
            count = (original_frames + 1) // 2
            destination = args.output / f"{row['session']}.npy"
            features = np.lib.format.open_memmap(destination, mode="w+", dtype=np.float32, shape=(count, 768))
            context_end = np.empty(count, dtype=np.float64)
            elapsed = []
            for index, (start, end, left, right) in enumerate(windows(count)):
                before = time.perf_counter()
                segment = input_window(audio, left, right)
                inputs = processor(segment, sampling_rate=RATE, return_tensors="pt").input_values.to(args.device)
                encoded = net(inputs).last_hidden_state[0].cpu().numpy()
                if encoded.shape != (right - left, 768) or not np.isfinite(encoded).all():
                    raise ValueError("Invalid feature output")
                features[start:end] = encoded[start - left:end - left]
                # EOF padding requires knowledge of the end; this is never a live-ready time.
                context_end[start:end] = min(len(audio), (right - 1) * STRIDE + RECEPTIVE) / RATE
                elapsed.append(time.perf_counter() - before)
                if index % 50 == 0:
                    print(json.dumps({"session": row["session"], "source_seconds": end * .02,
                                      "work_seconds": sum(elapsed)}), flush=True)
            features.flush()
            del features
            context_path = args.output / f"{row['session']}-context.npy"
            np.save(context_path, context_end)
            record = {"session": row["session"], "split": row["split"], "frames": count,
                      "original_frames": original_frames, "features_file": destination.name,
                      "features_sha256": digest(destination), "context_file": context_path.name,
                      "context_sha256": digest(context_path), "work_seconds": sum(elapsed),
                      "chunk_work_ms_p50_p95_max": (np.percentile(elapsed, [50, 95, 100]) * 1000).tolist()}
            records.append(record)
            (args.output / f"{row['session']}.json").write_text(json.dumps(record, indent=2) + "\n")
            print(json.dumps({"completed": row["session"], "work_seconds": sum(elapsed)}), flush=True)
    result = {"status": "offline_bidirectional_frozen_features_not_live", "resource": resource,
              "dataset_sha256": digest(args.data / "dataset.json"), "source_sha256": digest(__file__),
              "device": args.device, "model_type": net.config.model_type,
              "parameters": sum(p.numel() for p in net.parameters()),
              "central_ms": CENTER * 20, "side_context_ms": CONTEXT * 20,
              "stride_ms": 20, "convolution_receptive_ms": 25,
              "processor_do_normalize": processor.do_normalize,
              "feature_extract_norm": net.config.feat_extract_norm,
              "versions": {name: version(name) for name in ("torch", "transformers", "numpy", "safetensors")},
              "sessions": records, "mvp_acceptance_verified": False}
    (args.output / "features.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
