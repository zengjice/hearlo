#!/usr/bin/env python3
"""Exercise a selected generated audio source. This does not measure acoustic latency."""

import argparse
import hashlib
import json
import platform
from pathlib import Path
import selectors
import subprocess
import time


def started_line(process, timeout=10):
    with selectors.DefaultSelector() as selector:
        selector.register(process.stdout, selectors.EVENT_READ)
        if not selector.select(timeout):
            raise RuntimeError("Audio source did not start before deadline")
        line = process.stdout.readline()
    value = json.loads(line)
    if value.get("event") != "started":
        raise RuntimeError(f"Source startup failed: {value}")
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", type=Path, default=Path("build/local/HearloAudioProbe.app/Contents/MacOS/HearloAudioProbe"))
    parser.add_argument("--report", type=Path, default=Path("build/reports/process-tap-smoke.json"))
    parser.add_argument("--seconds", type=float, default=3)
    parser.add_argument("--output", help="Explicit physical output UID; its nominal rate is not changed")
    parser.add_argument("--analysis", action="store_true")
    parser.add_argument("--analysis-stall-ms", type=int, default=0)
    parser.add_argument("--playback-stall-ms", type=int, default=0, help="Inject a playback deadline miss and expect route failure")
    args = parser.parse_args()
    probe = args.probe.resolve(strict=True)
    if not 1 <= args.seconds <= 60:
        parser.error("--seconds must be between 1 and 60")
    if not 0 <= args.analysis_stall_ms <= 2000 or (args.analysis_stall_ms and not args.analysis):
        parser.error("--analysis-stall-ms must be 0–2000 and requires --analysis")
    if args.analysis_stall_ms and (args.analysis_stall_ms < 300 or args.seconds < args.analysis_stall_ms / 1000 + 1.5):
        parser.error("Stall observation needs at least 300ms suspension and 1.5s of additional test time")
    if args.playback_stall_ms and (not 50 <= args.playback_stall_ms <= 2000 or args.analysis_stall_ms):
        parser.error("Playback fault injection requires 50–2000ms and cannot combine with analysis stall")
    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "os": platform.mac_ver()[0],
        "architecture": platform.machine(),
        "probe_sha256": hashlib.sha256(probe.read_bytes()).hexdigest(),
        "scope": "Selected-process capture and forwarding callbacks with a generated -40dBFS test tone",
        "acoustic_latency_verified": False,
        "crash_recovery_verified": False,
        "filler_detection_verified": False,
        "analysis_enabled": args.analysis,
        "analysis_stall_ms": args.analysis_stall_ms,
        "playback_stall_ms": args.playback_stall_ms,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    output_option = ["--output", args.output] if args.output else []
    source = subprocess.Popen(
        [str(probe), "tone", "--seconds", str(args.seconds + 15), *output_option],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        report["source_started"] = started_line(source)
        command = [str(probe), "tap", "--pid", str(source.pid), "--seconds", str(args.seconds), *output_option]
        if args.analysis:
            command += ["--analysis", "1", "--analysis-stall-ms", str(args.analysis_stall_ms), "--metrics-ms", "100"]
        if args.playback_stall_ms:
            command += ["--playback-stall-ms", str(args.playback_stall_ms)]
        capture_started = time.monotonic()
        capture = subprocess.run(
            command,
            capture_output=True, text=True, timeout=args.seconds + 20,
        )
        report["capture_events"] = [json.loads(line) for line in capture.stdout.splitlines() if line.startswith("{")]
        report["capture_exit_code"] = capture.returncode
        report["capture_stderr"] = capture.stderr
        report["capture_wall_seconds"] = time.monotonic() - capture_started
        result = next((event for event in report["capture_events"] if event.get("event") == "finished"), {})
        if source.poll() is not None:
            raise RuntimeError("Generated source exited before forwarding verification completed")
        if args.playback_stall_ms:
            if (capture.returncode != 1 or not result.get("playback_stall_injected") or
                    result.get("playback", {}).get("fault") != 3 or result.get("format_changed", True) or
                    not result.get("nonzero_input_frames") or not result.get("nonzero_output_frames") or
                    result.get("layout_errors", 1)):
                raise RuntimeError("Expected playback underflow did not stop the active route cleanly")
            report["playback_deadline_fault_observed"] = True
        else:
            if capture.returncode or not result.get("nonzero_input_frames") or not result.get("nonzero_output_frames") or result.get("layout_errors", 1):
                raise RuntimeError("No valid selected-process audio was forwarded")
            playback = result.get("playback", {})
            if (playback.get("fault", 1) or result.get("format_changed", True) or
                    playback.get("captured_frames") != result["frames"] or playback.get("played_frames") != result["frames"]):
                raise RuntimeError("Playback worker missed a deadline or did not conserve device samples")
            route = next(event for event in report["capture_events"] if event.get("event") == "started")
            rate = route["device_sample_rate"]
            if (route["dsp_sample_rate"] != 48000 or not 0 < route["queue_prefill_ms"] <= 20 or
                    playback["normalized_frames"] != (result["frames"] * 48000 + rate - 1) // rate or
                    not result["frames"] <= playback["generated_frames"] <= result["frames"] + 1):
                raise RuntimeError("Playback normalization, conversion residue or fixed queue budget is invalid")
            report["software_pipeline_delay_ms"] = route["delay_frames"] / 48 + route["queue_prefill_ms"] + route["conversion_group_delay_ms"]
            if args.analysis:
                analysis = result.get("analysis", {})
                if (not analysis.get("samples") or not analysis.get("nonzero_samples") or
                        not analysis.get("mapped_chunks") or analysis.get("mapping_errors", 1)):
                    raise RuntimeError("No valid mapped 16kHz analysis received from the real callback")
                if (analysis["offered_frames"] != playback["normalized_frames"] or
                        analysis["offered_frames"] != analysis["queued_frames"] + analysis["dropped_frames"] or
                        analysis["queued_frames"] != analysis["processed_frames"] + analysis["skipped_frames"]):
                    raise RuntimeError("Analysis frame counters do not conserve captured samples")
                if args.analysis_stall_ms:
                    stalled = [event for event in report["capture_events"]
                               if event.get("event") == "progress" and event.get("analysis", {}).get("stall_active")]
                    if (len(stalled) < 2 or stalled[-1]["frames"] <= stalled[0]["frames"] or
                            stalled[-1]["nonzero_input_frames"] <= stalled[0]["nonzero_input_frames"] or
                            stalled[-1]["nonzero_output_frames"] <= stalled[0]["nonzero_output_frames"] or
                            any(event["analysis"]["processed_frames"] != stalled[0]["analysis"]["processed_frames"] for event in stalled)):
                        raise RuntimeError("Did not observe audio callback progress while analysis was suspended")
                    if (not analysis["stall_completed"] or not analysis["dropped_frames"] or not analysis["skipped_frames"] or
                            analysis["segments"] < 2 or analysis["processed_frames"] <= stalled[-1]["analysis"]["processed_frames"]):
                        raise RuntimeError("Analysis did not discard stale backlog and recover after suspension")
                    report["callback_frames_during_observed_stall"] = stalled[-1]["frames"] - stalled[0]["frames"]
                    report["nonzero_output_frames_during_observed_stall"] = stalled[-1]["nonzero_output_frames"] - stalled[0]["nonzero_output_frames"]
                    report["analysis_stall_isolation_observed"] = True
                elif analysis["dropped_frames"] or analysis["skipped_frames"] or analysis["segments"] != 1:
                    raise RuntimeError("Unforced analysis run dropped or skipped captured audio")
        report["result"] = "passed"
    except Exception as error:
        report["result"] = "failed"
        report["error"] = str(error)
    finally:
        if source.poll() is None:
            source.terminate()
        try:
            remaining, stderr = source.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            source.kill()
            remaining, stderr = source.communicate()
        report["source_events"] = [json.loads(line) for line in remaining.splitlines() if line.startswith("{")]
        report["source_exit_code"] = source.returncode
        report["source_stderr"] = stderr
        if source.returncode:
            report["result"] = "failed"
            report["error"] = "Generated source did not exit successfully"
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"result": report["result"], "report": str(args.report), "acoustic_latency_verified": False}))
    return 0 if report["result"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
