"""Native handoff races with owned synthetic children; no audio device is opened."""
import fcntl
import json
import os
from pathlib import Path
import plistlib
import select
import signal
import subprocess
import sys
import tempfile
import time


def fake_worker():
    scenario = os.environ["HEARLO_OUTPUT_TEST"]
    root = Path(os.environ["HEARLO_OUTPUT_TEST_ROOT"])
    args = sys.argv[1:]
    options = dict(zip(args[1::2], args[2::2]))
    uid = options["--output"]
    with (root / "children.jsonl").open("a") as log:
        log.write(json.dumps(dict(pid=os.getpid(), mode=args[0], uid=uid)) + "\n")
    if args[0] == "output-ready":
        if scenario == "switch_query_hang":
            time.sleep(10)
        time.sleep(.15 if not scenario.endswith("check") else .4)
        if scenario == "switch_reject":
            sys.exit(1)
        print(json.dumps(dict(event="output_readiness", state="accepted", audio_started=False,
                              output_uid="wrong" if scenario == "switch_bad_response" else uid)), flush=True)
        return
    assert args[0] == "tap"
    # An OS lock catches overlapping workers and is also released on SIGKILL.
    lock = (root / "active.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    count_file = root / "count"
    count = int(count_file.read_text()) + 1 if count_file.exists() else 1
    count_file.write_text(str(count))

    def emit(event, **fields):
        print(json.dumps(dict(event=event, stream_epoch=1, **fields)), flush=True)

    def finish(*_):
        if count == 1 and (scenario.endswith("release") or scenario.endswith("stall")):
            time.sleep(10 if scenario.endswith("stall") else .25)
        emit("finished")
        sys.exit(0)

    signal.signal(signal.SIGTERM, finish)
    if count > 1 and scenario in ("switch_rollback", "switch_restore_fail"):
        if count == 2 or scenario == "switch_restore_fail":
            emit("error", message="Injected output startup failure")
            return
    if count == 2 and scenario == "switch_deadline":
        time.sleep(10)
    if count == 2 and scenario.endswith("start"):
        time.sleep(.4)
    emit("route_prepared")
    emit("started")
    frames = requests = 0
    revision = 1
    enabled = options["--processing-enabled"] == "1"
    idle_until = time.monotonic() + 2.6
    while True:
        if select.select([sys.stdin], [], [], .05)[0]:
            command = sys.stdin.readline().strip()
            if command != "ping":
                assert command in ("pause", "resume"), command
                enabled = command == "resume"
                revision += 1
                emit("processing_requested")
        idle = scenario == "switch_idle" and (count == 1 or time.monotonic() < idle_until)
        if not idle:
            frames += 4800
        source = dict(state="idle" if idle else "playing",
                      observed_at_continuous_us=time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW) // 1000 - 10000,
                      selected_processes=1, playing_processes=int(not idle))
        failed = scenario == "switch_budget" and count == 1 and revision == 2
        if enabled and not failed:
            requests += 1
        emit("progress", frames=frames, layout_errors=0, nonzero_input_frames=frames, source_activity=source,
             nonzero_output_frames=frames,
             analysis={"detector": {"state": "failed" if failed else "ready" if enabled else "disabled",
                                     "applied_control_revision": revision, "requests": requests}},
             playback={"detection": {"accepted": requests}})


def main():
    probe = str(Path(sys.argv[1]).resolve())
    scenarios = sys.argv[2:] or ["switch_success", "switch_processing", "switch_roundtrip", "switch_idle", "switch_reject", "switch_query_hang", "switch_bad_response",
                 "switch_rollback", "switch_restore_fail", "switch_deadline", "switch_budget",
                 "switch_stop_check", "switch_stop_release", "switch_stop_start", "switch_stop_stall",
                 "switch_disconnect_check", "switch_disconnect_release", "switch_disconnect_start"]
    results = []
    for scenario in scenarios:
        with tempfile.TemporaryDirectory(prefix="hearlo-output-test-") as directory:
            root = Path(directory)
            app = root / "Fixture.app"
            (app / "Contents/MacOS").mkdir(parents=True)
            (app / "Contents/Info.plist").write_bytes(plistlib.dumps({
                "CFBundleIdentifier": "com.gravtice.hearlo.tests.output", "CFBundleExecutable": "fixture",
                "CFBundlePackageType": "APPL"}))
            (app / "Contents/MacOS/fixture").write_text("#!/bin/sh\nexit 0\n")
            (app / "Contents/MacOS/fixture").chmod(0o700)
            worker = root / "worker"
            worker.write_text("#!" + sys.executable + "\n" + Path(__file__).read_text())
            worker.chmod(0o700)
            result = subprocess.run([probe, str(worker), str(app), scenario], capture_output=True,
                text=True, timeout=12, env=dict(os.environ, HEARLO_OUTPUT_TEST=scenario,
                                               HEARLO_OUTPUT_TEST_ROOT=directory))
            report = json.loads(result.stdout)
            assert result.returncode == 0 and report["status"] == "passed", (scenario, report, result.stderr)
            if scenario == "switch_idle":
                assert report["settled"]["waiting_for_source"] and report["settled"]["probe"]["frames"] == 0, report
            children = [json.loads(line) for line in (root / "children.jsonl").read_text().splitlines()]
            observed_workers = {entry["state"]["worker_pid"] for entry in report["trace"]} - {0}
            worker_pids = observed_workers | {c["pid"] for c in children if c["mode"] == "tap"}
            for pid in observed_workers - {c["pid"] for c in children}:
                children.append(dict(pid=pid, mode="tap", executable_started=False))
            # Cancelled read-only queries are bounded at two seconds independently of the route.
            deadline = time.monotonic() + 2.5
            remaining = []
            while time.monotonic() < deadline:
                remaining = []
                for child in children:
                    try:
                        os.kill(child["pid"], 0)
                        remaining.append(child)
                    except ProcessLookupError:
                        pass
                if not remaining:
                    break
                time.sleep(.025)
            assert not remaining, (scenario, "Owned child survived", remaining)
            expected = 3 if scenario in ("switch_rollback", "switch_restore_fail", "switch_roundtrip") else 1 if scenario in (
                "switch_reject", "switch_query_hang", "switch_bad_response", "switch_stop_check",
                "switch_disconnect_check", "switch_stop_release", "switch_stop_stall") else 2
            assert len(worker_pids) == expected, (scenario, children)
            results.append(dict(scenario=scenario, status="passed", children=children,
                                settled_observed_ms=report["settled_observed_ms"]))
    print(json.dumps(dict(status="passed", synthetic=True, scenarios=results), indent=2))


if __name__ == "__main__":
    if os.environ.get("HEARLO_OUTPUT_TEST"):
        fake_worker()
    else:
        main()
