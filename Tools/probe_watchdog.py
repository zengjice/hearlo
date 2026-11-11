#!/usr/bin/env python3
"""S0 supervisor experiment. Kills only its own probe child on stalled callback progress."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import select
import selectors
import signal
import subprocess
import sys
import time


class OutputUnavailable(RuntimeError):
    pass


def emit(value):
    remaining = memoryview((json.dumps(value) + "\n").encode())
    deadline = time.monotonic() + .05
    descriptor = sys.stdout.fileno()
    while remaining:
        try:
            written = os.write(descriptor, remaining)
        except BlockingIOError:
            wait = deadline - time.monotonic()
            if wait <= 0 or not select.select([], [descriptor], [], wait)[1]:
                raise OutputUnavailable("Diagnostics reader is stalled")
        except OSError as error:
            raise OutputUnavailable("Diagnostics output is unavailable") from error
        else:
            if written == 0:
                raise OutputUnavailable("Diagnostics output made no progress")
            remaining = remaining[written:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source-pid", type=int)
    source.add_argument("--app", type=Path, help="Follow audio processes within this application bundle")
    parser.add_argument("--seconds", type=float, default=30, help="Run for 1–28800 seconds (up to 8 hours)")
    parser.add_argument("--stall-ms", type=float, default=500)
    parser.add_argument("--output", help="Explicit output-only device UID")
    parser.add_argument("--rebuilds", type=int, default=0)
    parser.add_argument("--rebuild-after-ms", type=int, default=0)
    parser.add_argument("--playback-stall-ms", type=int, default=0)
    parser.add_argument("--acoustic-threshold", type=float, help="Explicitly enable the experimental English detector")
    parser.add_argument("--control-stdin", action="store_true", help="Relay bounded pause/resume commands to the owned probe")
    args = parser.parse_args()
    if (args.source_pid is not None and args.source_pid <= 0) or not 1 <= args.seconds <= 28800 or not 250 <= args.stall_ms <= 2000:
        parser.error("Invalid PID, duration or watchdog deadline")
    if not 0 <= args.rebuilds <= 20:
        parser.error("Rebuild limit must be 0–20")
    if args.acoustic_threshold is not None and not 0 < args.acoustic_threshold <= 1:
        parser.error("Experimental acoustic threshold must be in (0,1]")
    if args.control_stdin and args.acoustic_threshold is None:
        parser.error("Processing control requires an explicit experimental acoustic detector")
    stopped = False

    def stop(_signal, _frame):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    command = [str(args.probe.resolve(strict=True)), "tap", "--seconds", str(args.seconds), "--metrics-ms", "100"]
    command += ["--app", str(args.app.resolve(strict=True))] if args.app is not None else ["--pid", str(args.source_pid)]
    for option, value in [("--output", args.output), ("--rebuilds", args.rebuilds),
                          ("--rebuild-after-ms", args.rebuild_after_ms),
                          ("--playback-stall-ms", args.playback_stall_ms),
                          ("--acoustic-threshold", args.acoustic_threshold)]:
        if value:
            command += [option, str(value)]
    if args.control_stdin:
        command += ["--control-stdin", "1"]
    child = subprocess.Popen(command, stdin=subprocess.PIPE if args.control_stdin else subprocess.DEVNULL,
                             stdout=subprocess.PIPE)
    pending = b""
    frames = 0
    epoch = 1
    phase = "preparing"
    ever_progressed = False
    last_progress = time.monotonic()
    deadline = last_progress + 5
    output_descriptor = sys.stdout.fileno()
    output_was_blocking = os.get_blocking(output_descriptor)
    try:
        # Diagnostics backpressure must not suspend child cleanup.
        os.set_blocking(output_descriptor, False)
        with selectors.DefaultSelector() as selector:
            selector.register(child.stdout, selectors.EVENT_READ)
            if args.control_stdin:
                selector.register(sys.stdin, selectors.EVENT_READ)
                os.set_blocking(child.stdin.fileno(), False)
            while not stopped and child.poll() is None:
                now = time.monotonic()
                if now >= deadline:
                    sent = datetime.now(timezone.utc).isoformat()
                    child.kill()
                    child.wait(timeout=5)
                    emit({"event": "watchdog_bypass", "child_pid": child.pid,
                          "reason": "callback_progress_timeout" if ever_progressed else "startup_timeout",
                          "stream_epoch": epoch, "phase": phase,
                          "last_callback_frames": frames, "last_progress_age_ms": (now - last_progress) * 1000,
                          "signal_timestamp": sent, "child_exit_code": child.returncode})
                    return 2
                ready = selector.select(min(.05, deadline - now))
                if not ready:
                    continue
                for key, _ in ready:
                    if key.fileobj is not sys.stdin:
                        continue
                    control = os.read(sys.stdin.fileno(), 64)
                    if control:
                        if os.write(child.stdin.fileno(), control) != len(control):
                            raise RuntimeError("Processing control pipe made incomplete progress")
                    else:
                        selector.unregister(sys.stdin)
                        child.stdin.close()
                if not any(key.fileobj is child.stdout for key, _ in ready):
                    continue
                block = os.read(child.stdout.fileno(), 8192)
                if not block:
                    break
                pending += block
                if len(pending) > 65536:
                    raise RuntimeError("Probe event line exceeds limit")
                while b"\n" in pending:
                    line, pending = pending.split(b"\n", 1)
                    event = json.loads(line)
                    kind = event.get("event")
                    if kind in {"route_prepared", "started", "progress", "finished", "app_sources_changed", "processing_requested"}:
                        if event.get("stream_epoch", 1) != epoch:
                            raise RuntimeError("Probe reported an unexpected stream epoch")
                    if kind == "processing_requested":
                        if not args.control_stdin or phase != "running":
                            raise RuntimeError("Probe changed processing in an invalid phase")
                        # A control acknowledgment is not callback progress.
                        emit(event)
                    elif kind == "app_sources_changed":
                        if phase not in {"preparing", "activating", "running"}:
                            raise RuntimeError("Probe changed app sources in an invalid phase")
                        # Membership and waiting-state changes are not playback progress.
                        emit(event)
                    elif kind == "route_prepared":
                        if phase == "preparing":
                            phase = "activating"
                            if epoch == 1:
                                last_progress = time.monotonic()
                                deadline = min(deadline, last_progress + args.stall_ms / 1000)
                        elif phase != "activating":
                            raise RuntimeError("Probe prepared a route in an invalid phase")
                    elif kind == "started":
                        if phase in {"preparing", "activating"}:
                            if epoch == 1 and phase == "preparing":
                                last_progress = time.monotonic()
                                deadline = min(deadline, last_progress + args.stall_ms / 1000)
                            phase = "running"
                            emit({"event": "watchdog_started", "child_pid": child.pid,
                                  "stream_epoch": epoch, "stall_ms": args.stall_ms})
                        elif phase != "running":
                            raise RuntimeError("Probe started a route in an invalid phase")
                    elif kind == "progress":
                        if phase != "running" or event["frames"] < frames:
                            raise RuntimeError("Probe callback timeline moved backwards or outside a running route")
                        if event["layout_errors"]:
                            raise RuntimeError("Probe reported an audio layout error")
                        if event["frames"] > frames:
                            frames = event["frames"]
                            ever_progressed = True
                            last_progress = time.monotonic()
                            deadline = last_progress + args.stall_ms / 1000
                        emit(event)
                    elif kind == "finished":
                        if phase != "running":
                            raise RuntimeError("Probe finished a route in an invalid phase")
                        phase = "stopping"
                        emit(event)
                    elif kind == "route_rebuild":
                        if (phase != "stopping" or epoch > args.rebuilds or
                                event.get("previous_stream_epoch") != epoch or
                                event.get("next_stream_epoch") != epoch + 1 or
                                not event.get("old_route_released")):
                            raise RuntimeError("Probe requested an invalid or excess route rebuild")
                        epoch += 1
                        frames = 0
                        phase = "preparing"
                        # Lifecycle messages never extend the last real callback deadline.
                        emit(event)
                    elif kind == "error":
                        raise RuntimeError(event.get("message", "Probe failed"))
            if stopped and child.poll() is None:
                child.terminate()
            try:
                child.wait(timeout=1)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=5)
            emit({"event": "watchdog_finished", "child_pid": child.pid,
                  "stream_epoch": epoch, "child_exit_code": child.returncode})
            return 0 if child.returncode == 0 else 1
    except OutputUnavailable:
        return 1
    except Exception as error:
        try:
            emit({"event": "error", "message": str(error)})
        except OutputUnavailable:
            pass
        return 1
    finally:
        try:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)
        finally:
            os.set_blocking(output_descriptor, output_was_blocking)


if __name__ == "__main__":
    sys.exit(main())
