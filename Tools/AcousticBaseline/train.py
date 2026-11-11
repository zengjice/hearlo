#!/usr/bin/env python3
"""Train an English-only research baseline; no model here is approved for live filtering."""

import argparse
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from model import CONTEXT, FillerTCN, LABELS, LastFrame


def attenuate_features(features, attenuation_db):
    # Attenuation preserves the original energy floor even when the cached
    # features have lost sub-floor energy. Positive amplification would not.
    shift = np.asarray(attenuation_db, dtype=np.float32)[:, None, None] * np.float32(np.log(10) / 10)
    return np.maximum(features - shift, np.log(np.float32(1e-8)))


def load_dataset(directory):
    manifest = json.loads((directory / "dataset.json").read_text())
    result = {}
    for row in manifest["sessions"]:
        path = directory / row["features_file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["features_sha256"]:
            raise ValueError(f"Feature digest mismatch: {path}")
        with np.load(path) as data:
            result.setdefault(row["split"], []).append((row, data["features"], data["labels"], data["normal_mask"]))
    return manifest, result


def validation_loss(model, rows, criterion):
    numerator, denominator = 0.0, 0
    model.eval()
    with torch.no_grad():
        for _, features, labels, _ in rows:
            for start in range(0, len(features), 2048):
                left = max(0, start - CONTEXT + 1)
                end = min(len(features), start + 2048)
                logits = model(torch.from_numpy(features[left:end].T.copy())[None])[:, :, start - left:]
                y = torch.from_numpy(labels[start:end].copy())[None]
                valid = int((y != -100).sum())
                if valid:
                    numerator += float(nn.functional.cross_entropy(logits, y, weight=criterion.weight,
                                                                    ignore_index=-100, reduction="sum"))
                    denominator += float(criterion.weight[y[y != -100]].sum())
    return numerator / denominator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(".cache/acoustic"))
    parser.add_argument("--output", type=Path, default=Path("build/models/acoustic-en-pilot"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--seed", type=int, default=24)
    parser.add_argument("--max-attenuation-db", type=float, default=0,
                        help="Random training-only attenuation in [0, value] dB; default disables augmentation")
    args = parser.parse_args()
    if min(args.epochs, args.steps, args.width) <= 0:
        parser.error("Training dimensions must be positive")
    if not math.isfinite(args.max_attenuation_db) or not 0 <= args.max_attenuation_db <= 24:
        parser.error("Training attenuation must be finite and between 0 and 24 dB")
    if args.output.exists():
        parser.error("Model output already exists; choose a new --output to preserve the previous experiment")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    augmentation_rng = np.random.default_rng(args.seed + 1)
    manifest, data = load_dataset(args.data)
    train_rows, dev_rows = data["train"], data["development"]
    all_features = np.concatenate([features[labels != -100] for _, features, labels, _ in train_rows])
    mean, std = all_features.mean(axis=0), np.maximum(all_features.std(axis=0), .1)
    model = FillerTCN(mean, std, args.width)
    counts = np.bincount(np.concatenate([labels[labels >= 0] for _, _, labels, _ in train_rows]), minlength=len(LABELS))
    weights = np.minimum(4.0, np.sqrt(counts.max() / np.maximum(counts, 1))).astype(np.float32)
    criterion = nn.CrossEntropyLoss(weight=torch.from_numpy(weights), ignore_index=-100)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0005, weight_decay=.01)
    args.output.mkdir(parents=True)
    history = []
    best_loss = float("inf")
    started = time.perf_counter()
    batch, chunk = 16, 256
    sampling_digest = hashlib.sha256()
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for _ in range(args.steps):
            xs, ys = [], []
            while len(xs) < batch:
                row_index = int(rng.integers(len(train_rows)))
                _, features, labels, _ = train_rows[row_index]
                start = int(rng.integers(CONTEXT - 1, len(features) - chunk))
                target = labels[start:start + chunk]
                if np.count_nonzero(target >= 0) < chunk // 2:
                    continue
                xs.append(features[start - CONTEXT + 1:start + chunk].T)
                ys.append(target)
                sampling_digest.update(f"{row_index}:{start}\n".encode())
            stacked = np.stack(xs)
            if args.max_attenuation_db:
                stacked = attenuate_features(stacked, augmentation_rng.uniform(0, args.max_attenuation_db, batch))
            x = torch.from_numpy(stacked)
            y = torch.from_numpy(np.stack(ys))
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)[:, :, CONTEXT - 1:]
            loss = criterion(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            losses.append(float(loss.detach()))
        dev_loss = validation_loss(model, dev_rows, criterion)
        row = {"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "development_loss": dev_loss,
               "elapsed_seconds": time.perf_counter() - started}
        history.append(row)
        print(json.dumps(row), flush=True)
        if dev_loss < best_loss:
            best_loss = dev_loss
            torch.save(model.state_dict(), args.output / "weights.pt")
    model.load_state_dict(torch.load(args.output / "weights.pt", weights_only=True))
    model.eval()
    export = LastFrame(model).eval()
    example = torch.randn(1, 40, CONTEXT)
    destination = args.output / "filler.onnx"
    torch.onnx.export(export, (example,), destination, input_names=["features"], output_names=["probabilities"],
                      opset_version=18, dynamo=False, external_data=False)
    onnx.checker.check_model(str(destination))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(destination), sess_options=options, providers=["CPUExecutionProvider"])
    errors = []
    for _ in range(20):
        example = torch.randn(1, 40, CONTEXT)
        with torch.no_grad():
            expected = export(example).numpy()
        actual = session.run(None, {"features": example.numpy()})[0]
        np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-5)
        errors.append(float(np.max(np.abs(actual - expected))))
    report = {"schema_version": 1, "language": "en", "status": "research_only_not_approved_for_live_filtering",
              "classes": LABELS, "width": args.width, "parameters": sum(p.numel() for p in model.parameters()),
              "context_frames": CONTEXT, "feature_lookahead_ms": 0, "hop_ms": 10, "window_ms": 20,
              "seed": args.seed, "history": history, "class_weights": weights.tolist(), "training_class_frames": counts.tolist(),
              "training_config": {"epochs": args.epochs, "steps_per_epoch": args.steps, "batch_size": batch,
                                  "target_chunk_frames": chunk, "optimizer": "AdamW", "learning_rate": .0005,
                                  "weight_decay": .01, "gradient_clip_norm": 5, "cpu_threads": 2,
                                  "selection": "minimum weighted development cross-entropy",
                                  "max_attenuation_db": args.max_attenuation_db,
                                  "augmentation_seed": args.seed + 1 if args.max_attenuation_db else None},
              "training_crop_sequence_sha256": sampling_digest.hexdigest(),
              "classes_without_training_examples": [LABELS[i] for i, count in enumerate(counts) if count == 0],
              "versions": {name: version(name) for name in ("torch", "onnx", "onnxruntime", "numpy")},
              "dataset_sha256": hashlib.sha256((args.data / "dataset.json").read_bytes()).hexdigest(),
              "dataset_splits": {split: [row[0]["session"] for row in rows] for split, rows in data.items()},
              "source_code_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in ("train.py", "model.py", "features.py")},
              "onnx_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
              "onnx_bytes": destination.stat().st_size, "onnx_parity_max_abs_error": max(errors),
              "data_attribution": manifest["attribution"], "data_license": manifest["license"],
              "human_labels_verified": False, "chinese_quality_verified": False, "mvp_acceptance_verified": False}
    (args.output / "model.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"model": str(destination), "parameters": report["parameters"], "onnx_parity_max_abs_error": max(errors)}))


if __name__ == "__main__":
    main()
