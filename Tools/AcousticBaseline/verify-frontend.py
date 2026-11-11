#!/usr/bin/env python3
"""Exercise native resampling, streaming features, ONNX and 48kHz gain without audio devices."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import onnxruntime as ort

from features import BINS, HOP, StreamingFeatures
from native_frontend import NativeAnalysis, NativeCapture, NativeRateConverter
from native_render import decisions, load_core, render_gain


def percentiles(values):
    return {key: float(np.percentile(values, percentile) * 1000)
            for key, percentile in (("p50", 50), ("p95", 95), ("p99", 99), ("max", 100))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("build/models/acoustic-en-pilot"))
    parser.add_argument("--core", type=Path, default=Path("build/local/libHearloReplayCore.dylib"))
    parser.add_argument("--seconds", type=int, default=10)
    parser.add_argument("--input-rate", type=int, choices=[44100, 48000], default=48000)
    parser.add_argument("--output-rate", type=int, choices=[44100, 48000], default=48000)
    parser.add_argument("--pace", choices=["realtime", "simulated"], default="realtime")
    parser.add_argument("--report", type=Path, default=Path("build/reports/analysis-frontend.json"))
    args = parser.parse_args()
    if not 1 <= args.seconds <= 180:
        parser.error("Duration must be between 1 and 180 seconds")
    metadata = json.loads((args.model / "model.json").read_text())
    model_path = args.model / "filler.onnx"
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != metadata["onnx_sha256"]:
        raise ValueError("ONNX digest mismatch")
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    model = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
    core = load_core(args.core)
    extractor = StreamingFeatures()
    history = np.zeros((1, BINS, metadata["context_frames"]), dtype=np.float32)
    frames = args.seconds * 100
    probabilities = np.zeros((frames, 5), dtype=np.float32)
    probabilities[:, 1] = 1
    available = np.empty(frames)
    capture_work, resample_work, output_work, total_work, source_age = [], [], [], [], []
    inference_count, output_samples, max_lateness, finish = 0, 0, 0., 0.
    output_frames = 0
    input_quantum = args.input_rate // 100
    with NativeCapture(args.input_rate, 2, library=core) as capture, \
         NativeAnalysis(2, library=core) as analysis, \
         NativeRateConverter(48000, args.output_rate, 2, library=core) as device_output:
        start = time.perf_counter()
        for frame in range(frames):
            t = (np.arange(input_quantum) + frame * input_quantum) / args.input_rate
            source = np.column_stack((.01 * np.cos(2 * np.pi * 440 * t) + .002 * np.cos(2 * np.pi * 10000 * t),
                                      .008 * np.cos(2 * np.pi * 880 * t))).astype(np.float32)
            captured_at = (frame + 1) * .01
            if args.pace == "realtime":
                remaining = start + captured_at - time.perf_counter()
                if remaining > 0:
                    time.sleep(remaining)
                max_lateness = max(max_lateness, time.perf_counter() - start - captured_at)
            before = time.perf_counter()
            normalized = capture.push(source)
            captured = time.perf_counter()
            capture_work.append(captured - before)
            if normalized.shape != (480, 2):
                raise RuntimeError("Capture conversion lost its 48kHz playback frame count")
            mono = analysis.push(normalized)
            resample_work.append(time.perf_counter() - captured)
            if mono.shape != (HOP,):
                raise RuntimeError("Analysis stream lost its expected sample count")
            output_start = time.perf_counter()
            converted_output = device_output.push(normalized)
            output_work.append(time.perf_counter() - output_start)
            if converted_output.shape != (args.output_rate // 100, 2) or not np.all(np.isfinite(converted_output)):
                raise RuntimeError("Output rate conversion lost finite stereo frames")
            output_frames += len(converted_output)
            output_samples += len(mono)
            history[:, :, :-1] = history[:, :, 1:]
            history[0, :, -1] = extractor.push(mono)
            if frame >= metadata["context_frames"] - 1:
                probabilities[frame] = model.run(None, {"features": history})[0][0]
                inference_count += 1
            mapped = analysis.map_interval(frame * HOP, (frame + 1) * HOP)
            if mapped is None or not 0 <= mapped[0] < mapped[1] <= (frame + 1) * 480:
                raise RuntimeError("Analysis output cannot map to the already captured source")
            source_age.append(((frame + 1) * 480 - mapped[1]) / 48)
            elapsed = time.perf_counter() - before
            total_work.append(elapsed)
            finish = max(captured_at, finish) + elapsed
            available[frame] = time.perf_counter() - start if args.pace == "realtime" else finish
        wall = time.perf_counter() - start
        if not np.all(np.isfinite(probabilities)) or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5):
            raise RuntimeError("Invalid ONNX probabilities")
        spans = []
        for span in decisions(probabilities, available, .9):
            mapped = analysis.map_interval(span["start"], span["end"])
            if mapped is not None:
                spans.append({**span, "start": mapped[0], "end": mapped[1]})
    gain = render_gain(args.seconds * 48000, spans, core, sample_rate=48000)
    if len(gain) != args.seconds * 48000 or not np.all(np.isfinite(gain)) or np.any((gain < 0) | (gain > 1)):
        raise RuntimeError("48kHz gain rendering violated length or finite-gain bounds")
    report = {"time": datetime.now().astimezone().isoformat(), "os": platform.mac_ver()[0],
              "architecture": platform.machine(), "pace": args.pace,
              "source": "Generated stereo tones in memory; no device capture or playback",
              "input_rate": args.input_rate, "analysis_rate": 16000, "render_rate": 48000,
              "output_rate": args.output_rate, "output_frames": output_frames,
              "input_frames": args.seconds * args.input_rate, "playback_frames": args.seconds * 48000,
              "analysis_samples": output_samples,
              "onnx_inferences": inference_count, "generated_signal_detection_spans": len(spans),
              "rendered_gain_samples": len(gain), "minimum_gain": float(gain.min()),
              "capture_filter_delay_ms": 96 / 44.1 if args.input_rate == 44100 else 0,
              "output_filter_delay_ms": 2 if args.output_rate == 44100 else 0,
              "filter_group_delay_ms": 2 + (96 / 44.1 if args.input_rate == 44100 else 0),
              "mapped_end_playback_age_ms": {"min": min(source_age), "max": max(source_age)},
              "source_seconds": args.seconds, "wall_seconds": wall,
              "capture_work_ms": percentiles(capture_work), "resample_work_ms": percentiles(resample_work),
              "output_work_ms": percentiles(output_work),
              "pipeline_work_ms": percentiles(total_work),
              "pipeline_work_seconds_per_source_second": sum(total_work) / args.seconds,
              "max_feed_lateness_ms": max_lateness * 1000 if args.pace == "realtime" else None,
              "native_core_sha256": hashlib.sha256(args.core.read_bytes()).hexdigest(),
              "model_sha256": metadata["onnx_sha256"],
              "source_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                for name in ("verify-frontend.py", "native_frontend.py", "native_render.py", "features.py")},
              "result": "passed", "model_quality_verified": False, "hardware_latency_verified": False,
              "limitations": ["Generated tones do not measure speech detection quality",
                              "Output conversion is timed on raw normalized PCM; native rate-converter tests separately cover fixed delay and gain before output conversion",
                              "Current model was trained on 16kHz data without this frontend; acoustic validation remains required",
                              "No Core Audio callback, worker queue, XPC, clock drift or physical device format change exercised"]}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"report": str(args.report), "result": report["result"],
                      "resample_work_ms": report["resample_work_ms"], "pipeline_work_ms": report["pipeline_work_ms"],
                      "model_quality_verified": False}))


if __name__ == "__main__":
    main()
