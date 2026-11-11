#!/usr/bin/env python3
"""Feed 20ms blocks without future audio; record when each KWS decision is available."""

import argparse
import hashlib
from importlib.metadata import version
import json
import platform
from pathlib import Path
import time
import wave

import numpy as np
import sherpa_onnx

from score import score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path(".cache/baseline"))
    parser.add_argument("--suite", choices=["fillers-en", "custom-en"], default="fillers-en")
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--pace", choices=["simulated", "realtime"], default="realtime")
    parser.add_argument("--report", type=Path, default=Path("build/reports/kws-baseline.json"))
    parser.add_argument("--buffer-ms", type=float, default=100)
    parser.add_argument("--trailing-blanks", type=int, default=1,
                        help="KWS finalization setting; 0 still requires a blank in sherpa-onnx 1.13.8")
    args = parser.parse_args()
    if args.seconds is not None and args.seconds <= 0:
        parser.error("--seconds must be positive")
    if not 0 <= args.buffer_ms <= 150:
        parser.error("--buffer-ms must be in [0, 150]")
    if args.trailing_blanks < 0:
        parser.error("--trailing-blanks must be nonnegative")
    model = args.cache / "sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20"
    paths = {"tokens": model / "tokens.txt", "keywords_file": args.cache / f"{args.suite}.keywords.txt"}
    for component in ("encoder", "decoder", "joiner"):
        suffix = ".onnx" if component == "decoder" else ".int8.onnx"
        paths[component] = model / f"{component}-epoch-13-avg-2-chunk-8-left-64{suffix}"
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Run prepare.py first: {path}")
    init_start = time.perf_counter()
    kws = sherpa_onnx.KeywordSpotter(**{key: str(path) for key, path in paths.items()},
                                   num_threads=1, keywords_score=1, keywords_threshold=.25,
                                   num_trailing_blanks=args.trailing_blanks, provider="cpu")
    stream = kws.create_stream()
    init_seconds = time.perf_counter() - init_start
    label_path = args.cache / ("ES2002a.fillers.json" if args.suite == "fillers-en" else "ES2002a.custom.json")
    labels = json.loads(label_path.read_text())
    detections, costs = [], []
    decoded_steps, simulated_finish = 0, 0.0
    max_feed_lateness = 0.0
    audio = args.cache / labels["audio"]
    input_hashes = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in {
        **paths, "audio": audio, "labels": label_path, "replay_script": Path(__file__),
        "score_script": Path(__file__).with_name("score.py")}.items()}
    start = time.perf_counter()
    with wave.open(str(audio)) as source:
        if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (1, 2, 16000):
            raise ValueError("Pilot expects 16kHz mono PCM16")
        frames = min(source.getnframes(), round(args.seconds * 16000)) if args.seconds else source.getnframes()
        fed = 0
        while fed < frames:
            count = min(320, frames - fed)
            samples = np.frombuffer(source.readframes(count), dtype="<i2").astype(np.float32) / 32768
            if len(samples) != count:
                raise ValueError("Truncated WAV")
            fed += count
            capture_time = fed / 16000
            if args.pace == "realtime":
                remaining = start + capture_time - time.perf_counter()
                if remaining > 0:
                    time.sleep(remaining)
                max_feed_lateness = max(max_feed_lateness, time.perf_counter() - start - capture_time)
            work_start = time.perf_counter()
            stream.accept_waveform(16000, samples)
            while kws.is_ready(stream):
                kws.decode_stream(stream)
                decoded_steps += 1
                detection = kws.keyword_spotter.get_result(stream)
                keyword = detection.keyword.strip()
                if keyword:
                    elapsed = time.perf_counter() - work_start
                    available_at = time.perf_counter() - start if args.pace == "realtime" else max(capture_time, simulated_finish) + elapsed
                    detections.append({"keyword": keyword, "available_at": available_at,
                                       "captured_until": capture_time,
                                       "raw_token_timestamps": list(detection.timestamps),
                                       "decode_step": decoded_steps})
                    kws.reset_stream(stream)
            elapsed = time.perf_counter() - work_start
            costs.append(elapsed)
            simulated_finish = max(capture_time, simulated_finish) + elapsed
    # No input_finished()/future silence is supplied: end-of-stream flush is not live behavior.
    wall_seconds = time.perf_counter() - start
    duration = frames / 16000
    result = {"schema_version": 1, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              "session": labels["session"], "split": labels["split"], "pace": args.pace, "suite": args.suite,
              "duration_seconds": duration, "wall_seconds": wall_seconds,
              "initialization_seconds": init_seconds, "buffer_ms": args.buffer_ms,
              "os": platform.mac_ver()[0], "architecture": platform.machine(),
              "versions": {name: version(name) for name in ("sherpa-onnx", "sherpa-onnx-core", "numpy")},
              "inputs_sha256": input_hashes,
              "model_settings": {"chunk_size": 8, "quantization": "encoder/joiner int8", "num_threads": 1,
                                 "keyword_threshold": .25, "keyword_score": 1,
                                 "trailing_blanks": args.trailing_blanks},
              "block_ms": 20, "decode_steps": decoded_steps, "detection_count": len(detections),
              "compute_realtime_factor": sum(costs) / duration,
              "block_work_ms": {key: float(np.percentile(costs, percentile) * 1000) for key, percentile in (("p50", 50), ("p95", 95), ("p99", 99), ("max", 100))},
              "max_feed_lateness_ms": max_feed_lateness * 1000 if args.pace == "realtime" else None,
              "boundary_note": "KWS token timestamps are diagnostic only, not acoustic boundaries. Scoring uses measured decision availability and provisional AMI labels.",
              "assessment": score(labels["events"], detections, duration, args.buffer_ms / 1000, labels.get("rules")),
              "detections": detections, "mvp_acceptance_verified": False}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    summary = {key: result[key] for key in ("pace", "duration_seconds", "detection_count", "compute_realtime_factor", "block_work_ms")}
    summary["assessment"] = {key: value for key, value in result["assessment"].items() if key != "events"}
    summary["report"] = str(args.report)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
