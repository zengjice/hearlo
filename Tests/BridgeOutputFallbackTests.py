"""Output-loss recovery with owned simulated children; never opens audio devices."""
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
    root = Path(os.environ["HEARLO_FALLBACK_ROOT"])
    scenario = os.environ["HEARLO_FALLBACK_SCENARIO"]
    args = sys.argv[1:]
    options = dict(zip(args[1::2], args[2::2]))
    with (root / "children.jsonl").open("a") as log:
        log.write(json.dumps(dict(pid=os.getpid(), mode=args[0], uid=options["--output"])) + "\n")
    if args[0] == "output-fallback":
        time.sleep(10 if scenario == "fallback_query_hang" else .3)
        if scenario == "fallback_reject":
            sys.exit(1)
        print(json.dumps(dict(event="output_fallback", state="accepted", audio_started=False,
            unavailable_uid="wrong" if scenario == "fallback_wrong_response" else options["--output"],
            output_uid=options["--output"] if scenario == "fallback_same_output" else "FallbackOutput")), flush=True)
        return
    assert args[0] == "tap"
    lock = (root / "active.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    second = options["--output"] == "FallbackOutput"
    enabled = options["--processing-enabled"] == "1"
    assert not second or not enabled
    revision = 1

    def emit(event, **fields):
        print(json.dumps(dict(event=event, stream_epoch=1, **fields)), flush=True)

    started = False

    def finish(*_):
        if started:
            emit("finished")
        sys.exit(0)

    signal.signal(signal.SIGTERM, finish)
    if scenario == "fallback_startup_loss" or second and scenario == "fallback_start_fail":
        emit("error", code="output_unavailable", message="Injected missing output")
        return
    if second and scenario == "fallback_stop_start":
        (root / "cancel-ready").write_text("ready")
    if second and scenario in ("fallback_start_hang", "fallback_stop_start"):
        time.sleep(10)
    emit("route_prepared")
    emit("started")
    started = True
    frames = requests = 0
    resume_at = time.monotonic() + .6
    trigger = root / ("lose-output-again" if second else "lose-output")
    while True:
        if trigger.exists():
            emit("error", code="unrelated" if scenario == "fallback_other_error" else "output_unavailable",
                 message="Injected output failure")
            return
        if select.select([sys.stdin], [], [], .05)[0]:
            command = sys.stdin.readline().strip()
            if not command:
                finish()
            if command != "ping":
                assert command in ("pause", "resume")
                enabled = command == "resume"
                revision += 1
                emit("processing_requested")
        idle = scenario == "fallback_idle" and (not second or time.monotonic() < resume_at)
        if not idle:
            frames += 4800
        source = dict(state="idle" if idle else "playing",
                      observed_at_continuous_us=time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW) // 1000 - 10000,
                      selected_processes=1, playing_processes=int(not idle))
        requests += int(enabled)
        emit("progress", frames=frames, layout_errors=0, nonzero_input_frames=frames, nonzero_output_frames=frames, source_activity=source,
            analysis={"detector": dict(state="ready" if enabled else "disabled", requests=requests,
                                       applied_control_revision=revision)}, playback={"detection": {"accepted": requests}})


def main():
    probe = str(Path(sys.argv[1]).resolve())
    scenarios = ["fallback_success", "fallback_idle", "fallback_processing", "fallback_reject", "fallback_wrong_response",
        "fallback_same_output", "fallback_query_hang", "fallback_start_fail", "fallback_start_hang",
        "fallback_stop_check", "fallback_stop_start", "fallback_disconnect", "fallback_repeat", "fallback_pin",
        "fallback_other_error", "fallback_startup_loss"]
    results = []
    for scenario in scenarios:
        with tempfile.TemporaryDirectory(prefix="hearlo-fallback-test-") as directory:
            root = Path(directory)
            app = root / "Source.app"
            (app / "Contents/MacOS").mkdir(parents=True)
            (app / "Contents/Info.plist").write_bytes(plistlib.dumps(dict(
                CFBundleIdentifier="com.gravtice.hearlo.tests.fallback", CFBundleExecutable="Source", CFBundlePackageType="APPL")))
            (app / "Contents/MacOS/Source").write_text("#!/bin/sh\nexit 0\n")
            (app / "Contents/MacOS/Source").chmod(0o700)
            worker = root / "worker"
            worker.write_text("#!" + sys.executable + "\n" + Path(__file__).read_text())
            worker.chmod(0o700)
            mode = "expect_failure" if scenario == "fallback_startup_loss" else scenario
            run = subprocess.run([probe, str(worker), str(app), mode, str(root / "lose-output")],
                capture_output=True, text=True, timeout=12,
                env=dict(os.environ, HEARLO_FALLBACK_ROOT=directory, HEARLO_FALLBACK_SCENARIO=scenario))
            report = json.loads(run.stdout)
            assert run.returncode == 0 and report["status"] == "passed", (scenario, report, run.stderr)
            if scenario == "fallback_idle":
                for stage in ("initial", "settled"):
                    assert report[stage]["waiting_for_source"] and report[stage]["probe"]["frames"] == 0, report
            children = [json.loads(line) for line in (root / "children.jsonl").read_text().splitlines()]
            observed = {entry["state"]["worker_pid"] for entry in report["trace"]} - {0}
            logged = {child["pid"] for child in children}
            children += [dict(pid=pid, mode="tap", executable_started=False) for pid in observed - logged]
            deadline = time.monotonic() + 2.5
            while time.monotonic() < deadline:
                remaining = [child for child in children if subprocess.run(
                    ["ps", "-p", str(child["pid"]), "-o", "command="], capture_output=True, text=True).stdout.strip()]
                if not remaining:
                    break
                time.sleep(.025)
            assert not remaining, (scenario, "Owned child survived", remaining)
            no_query = scenario in ("fallback_other_error", "fallback_startup_loss")
            assert sum(child["mode"] == "output-fallback" for child in children) == (0 if no_query else 1), (scenario, children)
            launched = scenario in ("fallback_success", "fallback_idle", "fallback_processing", "fallback_start_fail", "fallback_start_hang",
                                    "fallback_stop_start", "fallback_disconnect", "fallback_repeat", "fallback_pin")
            assert sum(child["mode"] == "tap" for child in children) == (2 if launched else 1), (scenario, children)
            results.append(dict(scenario=scenario, children=children, result=report))
    print(json.dumps(dict(status="passed", synthetic_audio=True, scenarios=results), indent=2))


if __name__ == "__main__":
    if os.environ.get("HEARLO_FALLBACK_SCENARIO"):
        fake_worker()
    else:
        main()
