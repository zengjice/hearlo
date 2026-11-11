#!/usr/bin/env python3
"""Measure fixed-window development predictions under attenuation, without quality claims."""

import argparse
import hashlib
import json
from pathlib import Path
import wave

import numpy as np
import onnxruntime as ort

from features import HOP, SAMPLE_RATE, extract


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(".cache/acoustic-expanded-v3"))
    parser.add_argument("--audio", type=Path, default=Path(".cache/baseline"))
    parser.add_argument("--models", type=Path, nargs="+", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Report already exists; choose a new path")
    manifest_path = args.data / "dataset.json"
    manifest = json.loads(manifest_path.read_text())
    if sha(Path(__file__).with_name("features.py")) != manifest["feature_code_sha256"]:
        raise ValueError("Feature definition differs from frozen data")
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    models = []
    for root in args.models:
        card = json.loads((root / "model.json").read_text())
        if card["dataset_sha256"] != sha(manifest_path) or card["onnx_sha256"] != sha(root / "filler.onnx"):
            raise ValueError("Dataset or model digest mismatch")
        models.append((root, card, ort.InferenceSession(str(root / "filler.onnx"), sess_options=options,
                                                       providers=["CPUExecutionProvider"])))
    report = {"purpose": "sampled frame sensitivity; not continuous gain rendering or human acceptance",
              "gain_db": [0, -6, -12, -18], "window_selection": "1024 evenly spaced development frames with full model context",
              "dataset_sha256": sha(manifest_path), "code_sha256": sha(__file__), "sessions": []}
    for row in manifest["sessions"]:
        if row["split"] != "development":
            continue
        audio_path = args.audio / f"{row['session']}.Mix-Headset.wav"
        data_path = args.data / row["features_file"]
        if sha(audio_path) != row["sha256"] or sha(data_path) != row["features_sha256"]:
            raise ValueError("Audio or feature digest mismatch")
        with np.load(data_path) as data:
            original_features, labels = data["features"], data["labels"]
        with wave.open(str(audio_path)) as source:
            if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (SAMPLE_RATE, 1, 2):
                raise ValueError("Expected 16kHz mono PCM16")
            audio = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").astype(np.float32) / 32768
        indices = np.linspace(max(card["context_frames"] for _, card, _ in models) - 1,
                              len(original_features) - 1, 1024, dtype=np.int64)
        target = labels[indices]
        result = {"session": row["session"], "audio_sha256": row["sha256"], "features_sha256": row["features_sha256"],
                  "frame_indices": indices.tolist(), "label_counts": np.bincount(target[target >= 0], minlength=5).tolist(),
                  "models": []}
        baselines = {}
        model_rows = {str(root): {"model": str(root), "onnx_sha256": card["onnx_sha256"], "levels": []}
                      for root, card, _ in models}
        for db in report["gain_db"]:
            features = extract(audio * np.float32(10 ** (db / 20)))
            if db == 0:
                np.testing.assert_allclose(features, original_features, atol=2e-5, rtol=2e-5)
            for root, card, runtime in models:
                context = card["context_frames"]
                probabilities = np.stack([runtime.run(None, {"features": np.ascontiguousarray(
                    features[frame - context + 1:frame + 1].T[None])})[0][0] for frame in indices])
                if db == 0:
                    baselines[str(root)] = probabilities
                baseline = baselines[str(root)]
                predicted = probabilities.argmax(axis=1)
                valid = target >= 0
                matrix = np.bincount(target[valid] * 5 + predicted[valid], minlength=25).reshape(5, 5)
                model_rows[str(root)]["levels"].append({"gain_db": db,
                    "argmax_changes_from_original": int(np.count_nonzero(predicted != baseline.argmax(axis=1))),
                    "mean_probability_abs_delta": float(np.mean(np.abs(probabilities - baseline))),
                    "filler_true_positive_frames": int(np.count_nonzero((predicted >= 2) & (target >= 2))),
                    "normal_false_positive_frames": int(np.count_nonzero((predicted >= 2) & (target == 0))),
                    "confusion_matrix": matrix.tolist()})
        result["models"] = list(model_rows.values())
        report["sessions"].append(result)
    if not report["sessions"]:
        raise ValueError("No development recording to diagnose")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    print(json.dumps({"report": str(args.report), "sessions": len(report["sessions"])}))


if __name__ == "__main__":
    main()
