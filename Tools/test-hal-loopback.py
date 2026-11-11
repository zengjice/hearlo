#!/usr/bin/env python3
"""Exercise installed Hearlo HAL with an explicitly generated test source."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import time

def started_line(process):
    import selectors
    with selectors.DefaultSelector() as selector:
        selector.register(process.stdout, selectors.EVENT_READ)
        if not selector.select(10):
            raise RuntimeError("Audio process did not start before deadline")
        value = json.loads(process.stdout.readline())
    if value.get("event") != "started":
        raise RuntimeError(f"Audio process startup failed: {value}")
    return value


def stop(process):
    if process.poll() is None:
        process.terminate()
    try:
        stdout, stderr = process.communicate(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        stdout, stderr = process.communicate()
    return {"events": [json.loads(line) for line in stdout.splitlines() if line.startswith("{")],
            "exit_code": process.returncode, "stderr": stderr}


def verify_forwarding(report):
    for name, mode in [("source", "tone"), ("bridge", "bridge")]:
        process = report[name]
        events = process["events"]
        if process["exit_code"] or any(event.get("event") == "error" for event in events):
            raise RuntimeError(f"{name} reported a process or route error")
        finished = [event for event in events if event.get("event") == "finished"]
        if len(finished) != 1 or finished[0].get("mode") != mode:
            raise RuntimeError(f"{name} did not report one completed {mode} stream")
        final = finished[0]
        if (final.get("callbacks", 0) <= 0 or final.get("frames", 0) <= 0 or
                not 0 < final.get("nonzero_output_frames", 0) <= final["frames"] or
                final.get("layout_errors", 1) or final.get("format_changed", True)):
            raise RuntimeError(f"{name} did not produce valid nonzero output")
    final = next(event for event in report["bridge"]["events"] if event["event"] == "finished")
    if not 0 < final.get("nonzero_input_frames", 0) <= final["frames"]:
        raise RuntimeError("No valid virtual-loopback PCM received")
    playback = final.get("playback", {})
    if (playback.get("fault", 1) or playback.get("captured_frames") != final["frames"] or
            playback.get("played_frames") != final["frames"]):
        raise RuntimeError("Playback worker failed or did not conserve device samples")
    route = report["bridge_started"]
    rate, quantum = route["device_sample_rate"], route["callback_frames"]
    if (route.get("mode") != "bridge" or rate not in (44100, 48000) or
            route["dsp_sample_rate"] != 48000 or route["delay_frames"] != 4800 or
            not route.get("worker_realtime_scheduling") or not 0 < quantum <= rate / 50 or
            abs(route["queue_prefill_ms"] - 1000 * quantum / rate) > 1e-6 or
            final["callbacks"] * quantum != final["frames"] or
            playback["normalized_frames"] != (final["frames"] * 48000 + rate - 1) // rate or
            not final["frames"] <= playback["generated_frames"] <= final["frames"] + 1):
        raise RuntimeError("Playback format, frame accounting or fixed queue budget is invalid")
    return route["delay_frames"] / 48 + route["queue_prefill_ms"] + route["conversion_group_delay_ms"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", type=Path, default=Path("build/local/HearloAudioProbe.app/Contents/MacOS/HearloAudioProbe"))
    parser.add_argument("--report", type=Path, default=Path("build/reports/hal-loopback-smoke.json"))
    parser.add_argument("--seconds", type=float, default=3)
    parser.add_argument("--output", help="Explicit physical output UID; its nominal rate is not changed")
    args = parser.parse_args()
    if not 1 <= args.seconds <= 60:
        parser.error("--seconds must be between 1 and 60")
    probe = args.probe.resolve(strict=True)
    report = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "os": platform.mac_ver()[0],
              "probe_sha256": hashlib.sha256(probe.read_bytes()).hexdigest(),
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "scope": "Generated -40dBFS tone through installed Hearlo Speaker/Monitor to selected physical output",
              "output_uid": args.output,
              "acoustic_latency_verified": False, "crash_recovery_verified": False}
    output_option = ["--output", args.output] if args.output else []
    bridge = subprocess.Popen([str(probe), "bridge", "--seconds", str(args.seconds + 15), *output_option],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        report["bridge_started"] = started_line(bridge)
        source = subprocess.run([str(probe), "tone", "--output", "com.gravtice.hearlo.audio.speaker", "--seconds", str(args.seconds)],
                                capture_output=True, text=True, timeout=args.seconds + 15)
        report["source"] = {"events": [json.loads(line) for line in source.stdout.splitlines() if line.startswith("{")],
                            "exit_code": source.returncode, "stderr": source.stderr}
        if source.returncode:
            raise RuntimeError("Virtual-device test source failed")
        time.sleep(.2)
        report["result"] = "passed"
    except Exception as error:
        report["result"] = "failed"
        report["error"] = str(error)
    finally:
        report["bridge"] = stop(bridge)
        try:
            report["software_pipeline_delay_ms"] = verify_forwarding(report)
            report["forwarding_callbacks_verified"] = True
        except (KeyError, RuntimeError) as error:
            report["result"] = "failed"
            report["forwarding_callbacks_verified"] = False
            report.setdefault("error", str(error))
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"result": report["result"], "report": str(args.report)}))
    return 0 if report["result"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
