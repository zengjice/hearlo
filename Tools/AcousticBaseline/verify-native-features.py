#!/usr/bin/env python3
"""Compare native causal features with frozen public-audio features and ONNX windows."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import time
import wave

import numpy as np
import onnxruntime as ort

from features import BINS, HOP, SAMPLE_RATE
from native_features import NativeFeatures
from native_render import load_core


def digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path(".cache/acoustic-expanded-v3"))
    parser.add_argument("--audio", type=Path, default=Path(".cache/baseline"))
    parser.add_argument("--models", type=Path, nargs="+", default=[Path("build/models/acoustic-en-expanded-v3"),
                                                                   Path("build/models/acoustic-en-expanded-v3-w256")])
    parser.add_argument("--core", type=Path, default=Path("build/local/libHearloReplayCore.dylib"))
    parser.add_argument("--report", type=Path, default=Path("build/reports/native-features.json"))
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Report already exists; choose a new path to preserve prior evidence")
    manifest_path = args.data / "dataset.json"
    manifest = json.loads(manifest_path.read_text())
    if digest(Path(__file__).with_name("features.py")) != manifest["feature_code_sha256"]:
        raise ValueError("Python feature definition changed since dataset preparation")
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    models = []
    for path in args.models:
        card = json.loads((path / "model.json").read_text())
        if digest(manifest_path) != card["dataset_sha256"] or digest(path / "filler.onnx") != card["onnx_sha256"]:
            raise ValueError("Model or dataset digest mismatch")
        models.append((path, card, ort.InferenceSession(str(path / "filler.onnx"), sess_options=options,
                                                       providers=["CPUExecutionProvider"])))
    core = load_core(args.core)
    report = {"purpose": "native feature parity; no effect, realtime or device acceptance",
              "python": platform.python_version(), "numpy": np.__version__, "onnxruntime": ort.__version__,
              "dataset_sha256": digest(manifest_path), "core": str(args.core), "core_sha256": digest(args.core),
              "feature_atol": 2e-5, "feature_rtol": 2e-5, "probability_atol": 2e-6, "probability_rtol": 2e-5,
              "chunk_samples": [86, 320, 511], "sessions": []}
    for row in manifest["sessions"]:
        if row["split"] not in ("development", "pilot"):
            continue
        audio_path = args.audio / f"{row['session']}.Mix-Headset.wav"
        features_path = args.data / row["features_file"]
        if digest(audio_path) != row["sha256"] or digest(features_path) != row["features_sha256"]:
            raise ValueError("Public audio or cached feature digest mismatch")
        with np.load(features_path) as data:
            reference = data["features"]
        with wave.open(str(audio_path)) as source:
            if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (SAMPLE_RATE, 1, 2):
                raise ValueError("Expected 16kHz mono PCM16")
            audio = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").astype(np.float32) / 32768
        native = np.empty_like(reference)
        offset = count = step = 0
        with NativeFeatures(core) as extractor:
            started = time.perf_counter()
            while offset < len(audio):
                size = report["chunk_samples"][step % len(report["chunk_samples"])]
                block = audio[offset:offset + size]
                output = extractor.push(block)
                native[count:count + len(output)] = output
                count += len(output)
                offset += len(block)
                step += 1
            seconds = time.perf_counter() - started
        if count != len(reference) or count != len(audio) // HOP:
            raise ValueError("Native row count differs from frozen data")
        np.testing.assert_allclose(native, reference, atol=report["feature_atol"], rtol=report["feature_rtol"])
        error = np.abs(native - reference)
        result = {"session": row["session"], "split": row["split"], "audio_sha256": row["sha256"],
                  "features_sha256": row["features_sha256"], "samples": len(audio), "feature_rows": count,
                  "max_feature_abs_error": float(error.max()), "mean_feature_abs_error": float(error.mean()),
                  "offline_feature_seconds_including_python_bridge": seconds, "model_windows": []}
        for path, card, model in models:
            context = card["context_frames"]
            indices = set(np.linspace(context - 1, count - 1, 128, dtype=np.int64).tolist())
            for event in row["events"]:
                for point in (event["start"], (event["start"] + event["end"]) / 2, event["end"]):
                    indices.add(min(count - 1, max(context - 1, int(point * SAMPLE_RATE / HOP))))
            indices = sorted(indices)
            actual, expected = [], []
            for frame in indices:
                for features, destination in ((native, actual), (reference, expected)):
                    window = np.ascontiguousarray(features[frame - context + 1:frame + 1].T[None])
                    destination.append(model.run(None, {"features": window})[0][0])
            actual, expected = np.stack(actual), np.stack(expected)
            np.testing.assert_allclose(actual, expected, atol=report["probability_atol"], rtol=report["probability_rtol"])
            differences = {}
            for threshold in (.5, .7, .8, .9, .95, .98, .99, .995):
                a = (actual.argmax(axis=1) >= 2) & (actual.max(axis=1) >= threshold)
                b = (expected.argmax(axis=1) >= 2) & (expected.max(axis=1) >= threshold)
                differences[str(threshold)] = int(np.count_nonzero(a != b))
            result["model_windows"].append({"model": str(path), "onnx_sha256": card["onnx_sha256"],
                "selection": "128 evenly spaced frames plus all candidate event starts/midpoints/ends",
                "frame_indices": indices, "max_probability_abs_error": float(np.max(np.abs(actual - expected))),
                "argmax_changes": int(np.count_nonzero(actual.argmax(axis=1) != expected.argmax(axis=1))),
                "single_frame_filler_gate_changes": differences})
        report["sessions"].append(result)
        print(json.dumps({"session": row["session"], "rows": count,
                          "max_feature_abs_error": result["max_feature_abs_error"]}), flush=True)
    if not report["sessions"]:
        raise ValueError("Dataset contains no development or pilot sessions")
    paths = ["AudioCore/LogMelFeatures.cpp", "AudioCore/include/hearlo/LogMelFeatures.hpp", "AudioCore/ReplayCAPI.cpp",
             "AudioCore/include/hearlo/ReplayCAPI.h", "CMakeLists.txt", "Tests/LogMelFeaturesTests.cpp",
             "Tools/AcousticBaseline/features.py", "Tools/AcousticBaseline/native_features.py",
             "Tools/AcousticBaseline/test_native_features.py", "Tools/AcousticBaseline/verify-native-features.py"]
    report["source_sha256"] = {path: digest(path) for path in paths}
    report["passed"] = True
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x") as output:
        json.dump(report, output, indent=2, ensure_ascii=False)
        output.write("\n")


if __name__ == "__main__":
    main()
