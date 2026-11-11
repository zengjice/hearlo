#!/usr/bin/env python3
"""Observe Core Audio mute cleanup for our generated source; not acoustic recovery proof."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import queue
import signal
import subprocess
import sys
import threading
import time


class Events:
    def __init__(self, process):
        self.process = process
        self.queue = queue.Queue(maxsize=256)
        self.dropped = 0
        self.thread = threading.Thread(target=self.read, daemon=True)
        self.thread.start()

    def read(self):
        for line in self.process.stdout:
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            try:
                self.queue.put_nowait(value)
            except queue.Full:
                self.dropped += 1
        try:
            self.queue.put_nowait({"event": "reader_closed"})
        except queue.Full:
            self.dropped += 1

    def wait(self, predicate, timeout=5):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                event = self.queue.get(timeout=max(.001, deadline - time.monotonic()))
            except queue.Empty:
                break
            if predicate(event):
                return event
            if event.get("event") in {"error", "reader_closed"}:
                raise RuntimeError(f"Event stream ended: {event}")
        raise TimeoutError("Expected event did not arrive before deadline")


def finish(process, force=False):
    if process.poll() is None:
        process.kill() if force else process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)
    return {"exit_code": process.returncode, "stderr": process.stderr.read()}


def log_event(events, pid, action, timeout=5):
    name = f"Hearlo S0 PID {pid}"
    return events.wait(lambda event: name in event.get("eventMessage", "")
                       and f"HALS_Client::{action}: Process" in event.get("eventMessage", ""), timeout)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", type=Path, default=Path("build/local/HearloAudioProbe.app/Contents/MacOS/HearloAudioProbe"))
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--report", type=Path, default=Path("build/reports/tap-lifecycle.json"))
    parser.add_argument("--suspend-seconds", type=float, default=1)
    parser.add_argument("--watchdog", action="store_true", help="Also test a separate-process probe supervisor")
    args = parser.parse_args()
    if not 1 <= args.trials <= 50 or not .2 <= args.suspend_seconds <= 5:
        parser.error("Trials must be 1–50; suspension must be 0.2–5s")
    probe = args.probe.resolve(strict=True)
    report = {"time": datetime.now(timezone.utc).isoformat(), "os": platform.mac_ver()[0],
              "probe_sha256": hashlib.sha256(probe.read_bytes()).hexdigest(),
              "test_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "watchdog_sha256": hashlib.sha256(Path(__file__).with_name("probe_watchdog.py").read_bytes()).hexdigest() if args.watchdog else None,
              "scope": "Core Audio mute lifecycle for one generated -40dBFS tone process",
              "recorded_audio": False, "audible_recovery_verified": False,
              "hardware_latency_verified": False, "trials": []}
    log = subprocess.Popen(["/usr/bin/log", "stream", "--style", "ndjson", "--level", "default", "--predicate",
                            'process == "coreaudiod" AND eventMessage CONTAINS "Hearlo S0 PID"'],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    logs = Events(log)
    source = None
    tap = None
    try:
        time.sleep(.5)
        if log.poll() is not None:
            raise RuntimeError("Cannot read Core Audio lifecycle logs")
        source = subprocess.Popen([str(probe), "tone", "--seconds", str(args.trials * 8 + 30)],
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        source_events = Events(source)
        report["source_started"] = source_events.wait(lambda event: event.get("event") == "started")
        modes = ["graceful"] + ["sigkill"] * args.trials + ["sigstop_then_sigkill"]
        if args.watchdog:
            modes += ["sigstop_watchdog"] * args.trials
        for index, mode in enumerate(modes):
            command = [str(probe), "tap", "--pid", str(source.pid), "--seconds", "30", "--metrics-ms", "100"]
            if mode == "sigstop_watchdog":
                command = [sys.executable, str(Path(__file__).with_name("probe_watchdog.py")), "--probe", str(probe),
                           "--source-pid", str(source.pid), "--stall-ms", "500"]
            tap = subprocess.Popen(command,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            events = Events(tap)
            started = events.wait(lambda event: event.get("event") in {"started", "watchdog_started"})
            audio_pid = started.get("child_pid", tap.pid)
            progress = events.wait(lambda event: event.get("event") == "progress" and event.get("nonzero_input_frames", 0) > 0)
            if progress["layout_errors"]:
                raise RuntimeError("Audio layout errors before fault injection")
            added = log_event(logs, audio_pid, "AddMuter")
            row = {"index": index, "mode": mode, "pid": audio_pid, "valid_audio_before_fault": progress,
                   "mute_added_timestamp": added["timestamp"]}
            if mode == "sigstop_then_sigkill":
                tap.send_signal(signal.SIGSTOP)
                try:
                    removed = log_event(logs, tap.pid, "RemoveMuter", args.suspend_seconds)
                    row["mute_removed_during_suspension"] = True
                    row["suspension_remove_timestamp"] = removed["timestamp"]
                except TimeoutError:
                    row["mute_removed_during_suspension"] = False
                row["suspension_seconds_observed"] = args.suspend_seconds
            sent = datetime.now(timezone.utc)
            if mode == "sigstop_watchdog":
                os.kill(audio_pid, signal.SIGSTOP)
                row["watchdog"] = events.wait(lambda event: event.get("event") == "watchdog_bypass", timeout=3)
                if row["watchdog"]["reason"] != "callback_progress_timeout":
                    raise RuntimeError("Watchdog did not detect callback progress failure")
            elif mode == "graceful":
                tap.terminate()
            else:
                tap.kill()
            if mode == "sigstop_then_sigkill" and row["mute_removed_during_suspension"]:
                row["mute_already_removed_before_kill"] = True
            else:
                removed = log_event(logs, audio_pid, "RemoveMuter")
                timestamp = datetime.strptime(removed["timestamp"], "%Y-%m-%d %H:%M:%S.%f%z")
                row["signal_to_mute_remove_log_ms"] = (timestamp - sent).total_seconds() * 1000
                row["mute_removed_timestamp"] = removed["timestamp"]
                if row["signal_to_mute_remove_log_ms"] < -10:
                    raise RuntimeError("Wall clock changed; lifecycle timing is invalid")
            if mode == "sigstop_watchdog":
                tap.wait(timeout=5)
            row["process"] = finish(tap, force=mode != "graceful")
            if mode == "sigstop_watchdog" and row["process"]["exit_code"] != 2:
                raise RuntimeError("Supervisor did not exit through its watchdog path")
            row["dropped_probe_events"] = events.dropped
            row["source_still_running"] = source.poll() is None
            report["trials"].append(row)
            print(json.dumps({"trial": index, "mode": mode, "mute_cleanup_observed": True}), flush=True)
            tap = None
            if not row["source_still_running"]:
                raise RuntimeError("Generated source stopped unexpectedly")
        report["result"] = "lifecycle_observed"
    except Exception as error:
        report["result"] = "incomplete"
        report["error"] = str(error)
    finally:
        if tap:
            # Let the supervisor reap its own child, including a SIGSTOP'ed probe.
            report["failed_tap_cleanup"] = finish(tap, force=mode != "sigstop_watchdog")
        if source:
            report["source_cleanup"] = finish(source)
        report["log_cleanup"] = finish(log)
        report["dropped_log_events"] = logs.dropped
        durations = sorted(row["signal_to_mute_remove_log_ms"] for row in report["trials"] if row["mode"] == "sigkill")
        if durations:
            report["sigkill_mute_log_ms"] = {"count": len(durations), "p95": durations[math.ceil(len(durations) * .95) - 1], "max": durations[-1]}
        watchdog = sorted(row["signal_to_mute_remove_log_ms"] for row in report["trials"] if row["mode"] == "sigstop_watchdog")
        if watchdog:
            report["sigstop_to_watchdog_mute_log_ms"] = {"count": len(watchdog), "p95": watchdog[math.ceil(len(watchdog) * .95) - 1], "max": watchdog[-1]}
        if logs.dropped:
            report["result"] = "incomplete"
            report["error"] = "Lifecycle log queue overflow"
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"result": report["result"], "report": str(args.report), "audible_recovery_verified": False}))
    return 0 if report["result"] == "lifecycle_observed" else 1


if __name__ == "__main__":
    main()
