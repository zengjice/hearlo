#!/usr/bin/env python3
"""Causal ONNX replay followed by native gain rendering; provisional research metrics."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import time
import wave

import numpy as np
import onnxruntime as ort

from features import BINS, HOP, SAMPLE_RATE, StreamingFeatures
from native_render import assess, decisions, load_core, render_gain


def predict(audio, model, context_frames, frames, pace):
    history = np.zeros((1, BINS, context_frames), dtype=np.float32)
    probabilities = np.zeros((frames, 5), dtype=np.float32)
    probabilities[:, 1] = 1
    available = np.empty(frames, dtype=np.float64)
    work = np.empty(frames, dtype=np.float64)
    extractor = StreamingFeatures()
    start = time.perf_counter()
    finish, max_lateness = 0.0, 0.0
    with wave.open(str(audio)) as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            raise ValueError("Expected 16kHz mono PCM16")
        for frame in range(frames):
            block = np.frombuffer(source.readframes(HOP), dtype="<i2").astype(np.float32) / 32768
            if len(block) != HOP:
                raise ValueError("Truncated WAV")
            capture_time = (frame + 1) * HOP / SAMPLE_RATE
            if pace == "realtime":
                remaining = start + capture_time - time.perf_counter()
                if remaining > 0:
                    time.sleep(remaining)
                max_lateness = max(max_lateness, time.perf_counter() - start - capture_time)
            before = time.perf_counter()
            history[:, :, :-1] = history[:, :, 1:]
            history[0, :, -1] = extractor.push(block)
            if frame >= context_frames - 1:
                probabilities[frame] = model.run(None, {"features": history})[0][0]
            work[frame] = time.perf_counter() - before
            finish = max(capture_time, finish) + work[frame]
            available[frame] = time.perf_counter() - start if pace == "realtime" else finish
    return probabilities, available, {"wall_seconds": time.perf_counter() - start,
        "compute_realtime_factor": float(work.sum() / (frames * .01)),
        "max_feed_lateness_ms": max_lateness * 1000 if pace == "realtime" else None,
        "frame_work_ms": {key: float(np.percentile(work, percentile) * 1000) for key, percentile in (("p50", 50), ("p95", 95), ("p99", 99), ("max", 100))}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("build/models/acoustic-en-pilot"))
    parser.add_argument("--data", type=Path, default=Path(".cache/acoustic"))
    parser.add_argument("--audio", type=Path, default=Path(".cache/baseline"))
    parser.add_argument("--split", choices=["development", "pilot"], default="development")
    parser.add_argument("--pace", choices=["simulated", "realtime"], default="simulated")
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--thresholds", type=float, nargs="+", default=[.5, .7, .8, .9, .95, .98, .99, .995])
    parser.add_argument("--report", type=Path, default=Path("build/reports/acoustic-development.json"))
    parser.add_argument("--core", type=Path, default=Path("build/debug/libHearloReplayCore.dylib"))
    args = parser.parse_args()
    if any(not 0 < t <= 1 for t in args.thresholds) or (args.seconds is not None and args.seconds < 1):
        parser.error("Thresholds must be in (0,1]; replay duration must be at least 1s")
    metadata = json.loads((args.model / "model.json").read_text())
    onnx_path = args.model / "filler.onnx"
    if hashlib.sha256(onnx_path.read_bytes()).hexdigest() != metadata["onnx_sha256"]:
        raise ValueError("ONNX digest mismatch")
    manifest_path = args.data / "dataset.json"
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != metadata["dataset_sha256"]:
        raise ValueError("Dataset changed since training")
    manifest = json.loads(manifest_path.read_text())
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    model = ort.InferenceSession(str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"])
    core = load_core(args.core)
    reports = []
    args.report.parent.mkdir(parents=True, exist_ok=True)
    for row in manifest["sessions"]:
        if row["split"] != args.split:
            continue
        path = args.data / row["features_file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["features_sha256"]:
            raise ValueError("Feature/label digest mismatch")
        audio = args.audio / f"{row['session']}.Mix-Headset.wav"
        if hashlib.sha256(audio.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError("Audio digest mismatch")
        with np.load(path) as data:
            count = len(data["labels"])
            frames = min(count, int(args.seconds * 100)) if args.seconds else count
            labels, normal = data["labels"][:frames], data["normal_mask"][:frames]
            uncertain = data["uncertain_mask"][:frames] if "uncertain_mask" in data else None
        print(json.dumps({"replay_started": row["session"], "seconds": frames * .01, "pace": args.pace}), flush=True)
        p, ready, timings = predict(audio, model, metadata["context_frames"], frames, args.pace)
        prediction_path = args.report.with_name(args.report.stem + f"-{row['session']}.npz")
        np.savez_compressed(prediction_path, probabilities=p, available_at=ready)
        events = [event for event in row["events"] if event["end"] <= frames * .01]
        results = []
        for threshold in args.thresholds:
            spans = decisions(p, ready, threshold)
            gain = render_gain(frames * HOP, spans, core)
            metrics = assess(gain, labels, events, normal, uncertain)
            results.append({"threshold": threshold, "submitted_spans": len(spans), **metrics})
            print(json.dumps({"session": row["session"], "threshold": threshold,
                              "clean_coverage": metrics["provisional_long_event_coverage"],
                              "normal_overlap_runs_per_hour": metrics["normal_speech_overlap_runs_per_hour"]}), flush=True)
        reports.append({"session": row["session"], "split": row["split"], "speakers": row["speakers"],
                        "timing": timings, "predictions": str(prediction_path),
                        "predictions_sha256": hashlib.sha256(prediction_path.read_bytes()).hexdigest(),
                        "threshold_results": results})
    result = {"schema_version": 1, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              "pace": args.pace, "os": platform.mac_ver()[0], "architecture": platform.machine(),
              "model_sha256": metadata["onnx_sha256"], "dataset_sha256": metadata["dataset_sha256"],
              "replay_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "renderer_sha256": hashlib.sha256(Path(__file__).with_name("native_render.py").read_bytes()).hexdigest(),
              "native_core_sha256": hashlib.sha256(args.core.read_bytes()).hexdigest(),
              "buffer_ms": 100, "attack_ms": 5, "release_ms": 10, "gain_db": -18,
              "render_rate": SAMPLE_RATE, "render_quantum_ms": 5, "positive_streak_frames": 3,
              "startup_passthrough_ms": (metadata["context_frames"] - 1) * 10,
              "reports": reports, "mvp_acceptance_verified": False,
              "limitations": ["English-only weak-label pilot; human boundary and semantic review pending",
                              "Normal-speech overlap is a signal proxy, not subjective semantic damage",
                              "Native gain measured at analysis sample rate; no hardware route, resampling or acoustic latency verified",
                              "Simulated scheduling does not include XPC or system audio scheduling",
                              "Threshold sweep is diagnostic; no threshold is enabled for user meetings"]}
    args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"report": str(args.report), "mvp_acceptance_verified": False}))


if __name__ == "__main__":
    main()
