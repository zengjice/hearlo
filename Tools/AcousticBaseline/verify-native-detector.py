#!/usr/bin/env python3
"""Compare native ONNX and XPC decisions with an existing public-audio replay.

This validates implementation parity, not model quality or device latency.
The fixed input is the first 60 seconds of the existing ES2006a recording.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import wave

import numpy as np

from native_render import decisions


def digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_spans(path):
    rows = []
    for line in path.read_text().splitlines():
        start, end, gain = line.split("\t")
        rows.append((int(start), int(end), float(gain)))
    return rows


def compare_spans(actual, expected):
    if len(actual) != len(expected) or not actual:
        raise ValueError("Decision count differs or no real attenuation decision was exercised")
    for row, reference in zip(actual, expected):
        if row[:2] != reference[:2] or abs(row[2] - reference[2]) > 1e-7:
            raise ValueError("Native decision interval/gain differs from the saved baseline")


def run(command, log_path, timeout):
    result = subprocess.run(command, text=True, capture_output=True, timeout=timeout)
    log_path.write_text(result.stdout + result.stderr)
    result.check_returncode()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    model_dir = Path("build/models/acoustic-en-expanded-v3-w256-gain18")
    model = model_dir / "filler.onnx"
    metadata = json.loads((model_dir / "model.json").read_text())
    report_path = Path("build/reports/acoustic-gain18-development.json")
    old_report = json.loads(report_path.read_text())
    old_row, = old_report["reports"]
    if old_row["session"] != "ES2006a" or digest(model) != metadata["onnx_sha256"] or old_report["model_sha256"] != digest(model):
        raise ValueError("Existing model or session binding changed")
    dataset = Path(".cache/acoustic-expanded-v3/dataset.json")
    if digest(dataset) != metadata["dataset_sha256"]:
        raise ValueError("Existing dataset binding changed")
    source_row, = [row for row in json.loads(dataset.read_text())["sessions"] if row["session"] == "ES2006a"]
    audio = Path(".cache/baseline/ES2006a.Mix-Headset.wav")
    if digest(audio) != source_row["sha256"]:
        raise ValueError("Existing public audio binding changed")
    prediction_path = Path(old_row["predictions"])
    if digest(prediction_path) != old_row["predictions_sha256"]:
        raise ValueError("Existing probabilities changed")
    with wave.open(str(audio)) as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (16000, 1, 2):
            raise ValueError("Expected existing 16kHz mono PCM16 audio")
        pcm = np.frombuffer(source.readframes(60 * 16000), dtype="<i2").astype(np.float32) / 32768
    if len(pcm) != 60 * 16000:
        raise ValueError("Incomplete public-audio prefix")
    input_path = args.output / "input.f32"
    pcm.tofile(input_path)
    with np.load(prediction_path) as old:
        expected = old["probabilities"][:6000].copy()
    if expected.shape != (6000, 5):
        raise ValueError("Incomplete saved probability prefix")
    threshold = .8  # Fixed diagnostic point; not a default or a quality selection.
    expected_spans = [(row["start"], row["end"], row["gain"])
                      for row in decisions(expected, np.arange(1, 6001) * .01, threshold)]
    native = args.build / "Detector/acoustic-detector-replay"
    host = args.build / "Detector/HearloDetectorProbe.app"
    xpc = host / "Contents/XPCServices/HearloDetector.xpc"
    runtime_model = xpc / "Contents/Resources/filler.onnx"
    runtime_metadata_path = xpc / "Contents/Resources/model.json"
    runtime_metadata = json.loads(runtime_metadata_path.read_text())
    if digest(runtime_model) != runtime_metadata["onnx_sha256"]:
        raise ValueError("Embedded runtime model digest differs from its metadata")
    if digest(runtime_model) != digest(model):
        conversion = runtime_metadata.get("stateful_runtime", {})
        if (conversion.get("reference_onnx_sha256") != digest(model) or
                conversion.get("source_weights_sha256") != digest(model_dir / "weights.pt")):
            raise ValueError("Embedded runtime model is not bound to the existing reference weights")
    native_rows, native_outputs = [], []
    for hop in (160, 320):
        probability_path = args.output / f"native-{hop}.f32"
        span_path = args.output / f"native-{hop}.tsv"
        command = [str(native), str(runtime_model), str(input_path), str(probability_path), str(span_path), str(threshold), str(hop)]
        result = run(command, args.output / f"native-{hop}.log", timeout=120)
        actual = np.fromfile(probability_path, dtype=np.float32).reshape(-1, 5)
        np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-5)
        np.testing.assert_array_equal(actual.argmax(axis=1), expected.argmax(axis=1))
        for gate in (.5, .7, .8, .9, .95, .98, .99, .995):
            np.testing.assert_array_equal(actual >= gate, expected >= gate)
        compare_spans(read_spans(span_path), expected_spans)
        native_rows.append({"hop_samples": hop, "probability_max_abs": float(np.max(np.abs(actual - expected))),
                            "metrics": json.loads(result.stdout), "probabilities_sha256": digest(probability_path),
                            "spans_sha256": digest(span_path)})
        native_outputs.append(actual)
    np.testing.assert_array_equal(*native_outputs)
    xpc_spans, xpc_report = args.output / "xpc.tsv", args.output / "xpc.json"
    command = [str(host / "Contents/MacOS/HearloDetectorProbe"), str(input_path), str(xpc_spans), str(xpc_report), str(threshold), "320"]
    run(command, args.output / "xpc.log", timeout=180)
    compare_spans(read_spans(xpc_spans), expected_spans)
    xpc_metrics = json.loads(xpc_report.read_text())
    if xpc_metrics["status"] != "passed" or xpc_metrics["samples"] != len(pcm) or xpc_metrics["spans"] != len(expected_spans):
        raise ValueError("Incomplete XPC replay")
    sources = [model, model_dir / "model.json", runtime_model, runtime_metadata_path, dataset, audio, prediction_path, report_path, Path(__file__),
               native, host / "Contents/MacOS/HearloDetectorProbe", xpc / "Contents/MacOS/HearloDetector",
               xpc / "Contents/Frameworks/libonnxruntime.1.dylib"]
    report = {"status": "passed", "scope": "60s existing public-audio native/XPC implementation parity",
              "session": "ES2006a", "input_samples": len(pcm), "threshold": threshold,
              "native": native_rows, "xpc": xpc_metrics, "sources": {str(path): digest(path) for path in sources},
              "probability_atol": 2e-6, "probability_rtol": 2e-5,
              "model_quality_passed": False, "physical_latency_verified": False, "live_playback_connected": False}
    (args.output / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": "passed", "native_rows": len(native_rows), "real_decisions": len(expected_spans)}))


if __name__ == "__main__":
    main()
