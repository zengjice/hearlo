"""Exercise the native supervisor with owned subprocesses; no audio devices open."""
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
import uuid


def fake_worker():
    args = sys.argv[1:]
    assert args[0] == "tap"
    options = dict(zip(args[1::2], args[2::2]))
    assert options["--seconds"] == "0"
    assert options["--control-stdin"] == "1"
    scenario = os.environ["HEARLO_TEST_WORKER_SCENARIO"]
    recovering_idle = scenario in ("source_idle_recovery", "source_idle_recovery_stop")
    recovery_marker = Path(os.environ["HEARLO_TEST_STAGE_MARKER"]) if recovering_idle else None
    recovery_count = int(recovery_marker.read_text()) if recovering_idle and recovery_marker.exists() else 0
    is_replacement = recovery_count > 0
    assert options["--processing-enabled"] == ("1" if is_replacement else "0")
    model = options.get("--detector-model", "light")
    strength = options["--processing-strength"]
    assert strength == "strong"
    assert int(options["--owner-pid"]) == os.getppid()
    epoch = 1

    def emit(event, **fields):
        print(json.dumps(dict(event=event, stream_epoch=epoch, **fields)), flush=True)

    def source_activity(playing):
        return dict(state="playing" if playing else "idle", selected_processes=3, playing_processes=int(playing),
                    observed_at_continuous_us=time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW) // 1000 - 122616)

    def finish(*_):
        emit("finished")
        sys.exit(0)

    signal.signal(signal.SIGTERM, finish)
    if scenario == "startup_stall":
        time.sleep(10)
        return
    if scenario == "malformed":
        print("not JSON", flush=True)
    elif scenario == "overlong":
        print("x" * 70000, flush=True)
    elif scenario == "wrong_epoch":
        print('{"event":"started","stream_epoch":9}', flush=True)
    elif scenario == "stage_early":
        for _ in range(150):
            emit("control_stage", stage="app_discovery")
            time.sleep(.05)
    else:
        if options.get("--wait-for-source") == "1":
            assert is_replacement or scenario == "source_idle_hang"
            signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
            for tick in range(120 if scenario == "source_idle_recovery_stop" else 18):
                if scenario == "source_idle_hang":
                    emit("source_observed", source_activity=source_activity(False))
                else:
                    emit("source_observed", source_activity={"state": "unknown"}, source_scan_pending_ms=tick * 80)
                if scenario == "source_idle_hang":
                    time.sleep(10)
                time.sleep(.08)
            emit("source_observed", source_activity=source_activity(True))
            signal.signal(signal.SIGTERM, finish)
        elif is_replacement:
            # Build 36 immediately activates the empty route and never reaches started.
            emit("route_prepared")
            time.sleep(10)
        if scenario == "stage_normal":
            emit("control_stage", stage="app_discovery")
            emit("control_stage", stage="tap_update")
            emit("control_stage", stage="idle")
        emit("route_prepared")
        emit("started")
        if scenario == "source_idle_delayed":
            observation = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW) // 1000 - 360000
            time.sleep(.09)
            emit("progress", frames=0, layout_errors=0, nonzero_input_frames=0,
                 source_activity=dict(state="idle", observed_at_continuous_us=observation, observation_age_us=360000,
                                      selected_processes=1, playing_processes=0))
            time.sleep(10)
        if scenario == "stage_invalid":
            emit("control_stage", stage="PRIVATE_PATH_SENTINEL")
        elif scenario == "stage_epoch":
            print('{"event":"control_stage","stream_epoch":9,"stage":"app_discovery"}', flush=True)
        elif scenario == "stage_after_finish":
            emit("finished")
            emit("control_stage", stage="app_discovery")
        elif scenario == "stage_restart":
            marker = Path(os.environ["HEARLO_TEST_STAGE_MARKER"])
            if not marker.exists():
                marker.write_text("first worker")
                emit("control_stage", stage="app_discovery")
        frames = requests = accepted = 0
        revision = 1
        enabled = options["--processing-enabled"] == "1"
        sample_id = None
        source_idle_at = None
        while True:
            if select.select([sys.stdin], [], [], .05)[0]:
                command = sys.stdin.readline().strip()
                if command in ("sample", "finish", "mark"):
                    if command == "sample":
                        if sample_id:
                            emit("effect_sample", sample={"state": "ready", "session_id": sample_id,
                                "frames": 4800, "retained_segments": 1, "marker_count": int(command == "mark"), "error": None})
                            time.sleep(.15)
                        sample_id = str(uuid.uuid4())
                        emit("effect_sample", sample={"state": "preparing", "session_id": sample_id,
                            "frames": 0, "retained_segments": 0, "error": None})
                        time.sleep(.05)
                    emit("effect_sample", sample={"state": "capturing" if command == "sample" else "ending" if command == "mark" else "ready",
                        "session_id": sample_id, "frames": 0 if command == "sample" else 4800,
                        "retained_segments": 1, "marker_count": int(command == "mark"), "error": None})
                    continue
                if command != "ping":
                    assert command in ("pause", "resume", "gentle", "strong", "mute", "qwen", "light"), command
                    if command in ("qwen", "light"):
                        model = "qwen-metal" if command == "qwen" else "light"
                    else:
                        enabled = command != "pause"
                    if command in ("gentle", "strong", "mute"):
                        strength = command
                    revision += 1
                    emit("processing_requested")
                    if scenario == "controller_lease":
                        with Path(os.environ["HEARLO_TEST_CONTROL_LOG"]).open("a") as log:
                            log.write(command + "\n")
            if scenario == "stage_chatter" and frames >= 9600:
                emit("control_stage", stage="app_discovery")
                continue
            if scenario == "stage_normal":
                emit("control_stage", stage="app_discovery")
                emit("control_stage", stage="tap_update")
                emit("control_stage", stage="idle")
            if scenario == "stage_rebuild" and epoch == 1 and frames >= 9600:
                emit("control_stage", stage="app_discovery")
                emit("finished")
                print(json.dumps(dict(event="route_rebuild", previous_stream_epoch=1,
                    next_stream_epoch=2, old_route_released=True)), flush=True)
                epoch = 2
                frames = 0
                emit("route_prepared")
                emit("started")
            source_fields = {}
            source_stalled = False
            simulate_gap = False
            if recovering_idle:
                simulate_gap = recovery_count < 2 and frames >= (60000, 120000)[recovery_count]
                source_stalled = simulate_gap
                source_fields["source_activity"] = source_activity(not source_stalled)
            elif scenario.startswith("source_") and (frames >= 60000 or scenario in ("source_idle_start", "source_idle_stop")):
                if source_idle_at is None:
                    source_idle_at = time.monotonic()
                elapsed = time.monotonic() - source_idle_at
                source_stalled = elapsed < 1.6 or scenario not in ("source_idle_resume", "source_idle_start", "source_exit_backlog")
                if scenario == "source_idle_hang" and elapsed >= .3:
                    time.sleep(10)
                if scenario == "source_idle_chatter":
                    emit("control_stage", stage="idle")
                    continue
                age = 500000 if scenario == "source_idle_stale" else 10000
                activity = {"state": "idle" if source_stalled else "playing",
                            "observed_at_continuous_us": time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW) // 1000 - age,
                            "selected_processes": 1, "playing_processes": 0 if source_stalled else 1}
                if scenario == "source_playing_stall":
                    activity.update(state="playing", playing_processes=1)
                if scenario == "source_exit_backlog" and elapsed < .55:
                    activity = {"state": "unknown"}
                    source_fields["source_membership_backlogged"] = True
                source_fields["source_activity"] = activity
            if simulate_gap:
                recovery_marker.write_text(str(recovery_count + 1))
            if scenario != "static_callbacks" and not source_stalled:
                frames += 4800
            if enabled:
                requests += 1
                accepted += 1
            emit("progress", frames=frames, layout_errors=int(scenario == "source_idle_layout" and source_stalled), **source_fields,
                 nonzero_input_frames=frames, nonzero_output_frames=frames,
                 analysis={"detector": {"state": "ready" if enabled else "disabled", "requests": requests,
                                         "applied_model": model, "applied_control_revision": revision, "applied_strength": strength}},
                 playback={"detection": {"accepted": accepted}})
            if simulate_gap:
                time.sleep(10)
    time.sleep(10)


def main():
    probe = str(Path(sys.argv[1]).resolve())
    results = []
    with tempfile.TemporaryDirectory(prefix="hearlo-bridge-test-") as directory:
        root = Path(directory)
        app = root / "Fixture.app"
        (app / "Contents/MacOS").mkdir(parents=True)
        (app / "Contents/Info.plist").write_bytes(plistlib.dumps({
            "CFBundleIdentifier": "com.gravtice.hearlo.tests.fixture", "CFBundleExecutable": "fixture",
            "CFBundlePackageType": "APPL"}))
        (app / "Contents/MacOS/fixture").write_text("#!/bin/sh\nexit 0\n")
        (app / "Contents/MacOS/fixture").chmod(0o700)
        worker = root / "worker"
        worker.write_text("#!" + sys.executable + "\n" + Path(__file__).read_text())
        worker.chmod(0o700)
        scenarios = sys.argv[2:] if len(sys.argv) > 2 else ["normal", "strength", "sampling", "hang_worker", "malformed", "overlong", "wrong_epoch", "static_callbacks", "startup_stall",
                         "stage_normal", "stage_chatter", "stage_invalid", "stage_early", "stage_epoch", "stage_rebuild", "stage_restart", "stage_after_finish", "launch_failure"]
        for scenario in scenarios:
            mode = ("hang_worker" if scenario == "stage_restart" else
                    "normal" if scenario in ("stage_normal", "stage_rebuild") else
                    "source_idle_resume" if scenario == "source_exit_backlog" else
                    scenario if scenario in ("normal", "strength", "sampling", "model_switch", "hang_worker", "controller_lease", "controller_lease_failure", "launch_failure", "source_idle_resume", "source_idle_start", "source_idle_stop", "source_idle_recovery", "source_idle_recovery_stop") else "expect_failure")
            started = time.monotonic()
            worker_path = root / "missing-worker" if scenario == "launch_failure" else worker
            completed = subprocess.run([probe, str(worker_path), str(app), mode, str(root / "controls.log")], capture_output=True,
                text=True, timeout=25 if scenario == "controller_lease" else 15, env=dict(os.environ, HEARLO_TEST_WORKER_SCENARIO=scenario,
                    HEARLO_TEST_CONTROL_LOG=str(root / "controls.log"),
                    HEARLO_TEST_STAGE_MARKER=str(root / f"stage-marker-{scenario}")))
            report = json.loads(completed.stdout)
            assert completed.returncode == 0 and report["status"] == "passed", (scenario, report, completed.stderr)
            if scenario == "source_exit_backlog":
                assert any(entry["state"]["probe"].get("source_membership_backlogged") for entry in report["trace"]), report
                assert report["idle"]["worker_pid"] == report["resumed"]["worker_pid"], report
            if scenario == "source_idle_recovery":
                assert report["resumed"]["idle_recovery_attempts"] == 2, report
                assert all(entry["state"]["phase"] != "failed" for entry in report["trace"]), report
            if scenario == "source_idle_recovery_stop":
                assert report["stopped"]["idle_recovery_attempts"] == 1, report
                assert all(entry["state"]["phase"] != "failed" for entry in report["trace"]), report
            expected_error = {"malformed": "Malformed audio worker event",
                "overlong": "Audio worker event exceeded its size limit",
                "wrong_epoch": "Audio worker reported an unexpected stream epoch",
                "static_callbacks": "Audio callback progress deadline expired",
                "startup_stall": "Audio callback progress deadline expired",
                "hang_worker": "Audio callback progress deadline expired",
                "stage_chatter": "Audio callback progress deadline expired",
                "stage_invalid": "Invalid audio control stage",
                "stage_early": "Audio callback progress deadline expired",
                "stage_after_finish": "Control stage changed after stopping",
                "stage_epoch": "Audio worker reported an unexpected stream epoch",
                "stage_restart": "Audio callback progress deadline expired"}.get(scenario)
            if scenario in ("source_idle_hang", "source_idle_stale", "source_idle_delayed", "source_playing_stall", "source_idle_chatter"):
                expected_error = "Audio callback progress deadline expired"
            elif scenario == "source_idle_layout":
                expected_error = "Invalid audio callback progress"
            if expected_error:
                assert report["failure"]["error"] == expected_error, (scenario, report["failure"])
            if scenario == "source_idle_hang":
                assert report["failure"]["idle_recovery_attempts"] == 1, report
            if scenario in ("source_idle_stale", "source_idle_delayed", "source_playing_stall"):
                assert report["failure"]["idle_recovery_attempts"] == 0, report
            if scenario == "source_idle_delayed":
                assert all(entry["state"]["phase"] != "running" for entry in report["trace"]), report
                failure = report["failure"]
                activity = failure["probe"]["source_activity"]
                assert activity["observation_age_us"] >= 450000 and "observed_at_continuous_us" not in activity, failure
                assert not failure["waiting_for_source"] and not failure["failure_progress"]["progressed"], failure
            if scenario in ("static_callbacks", "hang_worker", "stage_chatter", "startup_stall", "stage_early", "stage_restart"):
                captured = report["failure"]["failure_progress"]
                if scenario in ("startup_stall", "stage_early"):
                    assert captured["snapshot_age_us"] is None and captured["snapshot_event"] == "none", captured
                    assert captured["watchdog_phase"] == "preparing" and not captured["progressed"], captured
                else:
                    assert captured["snapshot_event"] == "progress" and captured["watchdog_phase"] == "running", captured
                    if scenario == "static_callbacks":
                        assert 0 <= captured["snapshot_age_us"] < 200000 and captured["frames"] == 0, captured
                    else:
                        assert captured["snapshot_age_us"] >= 450000 and captured["progressed"], captured
                if "after_stop" in report:
                    assert report["after_stop"]["failure_progress"] == captured, report
                if "restarted" in report:
                    assert report["restarted"]["failure_progress"] is None, report
            if scenario == "stage_chatter":
                failure = report["failure"]
                assert failure["control_stage"] == dict(stage="app_discovery", stream_epoch=1), failure
                assert failure["probe"]["event"] == "progress" and failure["probe"]["frames"] == 9600, failure
                assert 450000 <= failure["probe_age_us"] < 1000000, failure
            elif scenario == "stage_normal":
                assert report["initial"]["control_stage"] == dict(stage="idle", stream_epoch=1), report
            elif scenario == "stage_rebuild":
                assert report["initial"]["control_stage"] is None and report["initial"]["probe"]["stream_epoch"] == 2, report
            elif scenario == "stage_restart":
                assert report["failure"]["control_stage"] == dict(stage="app_discovery", stream_epoch=1), report
                assert report["restarted"]["control_stage"] is None, report
            elif scenario == "stage_early":
                assert report["failure"]["control_stage"] == dict(stage="app_discovery", stream_epoch=1), report
            pids = {entry["state"]["worker_pid"] for entry in report["trace"]} - {0}
            for pid in pids:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    pass
                else:
                    raise AssertionError(f"Owned worker {pid} survived {scenario}")
            results.append(dict(scenario=scenario, seconds=round(time.monotonic() - started, 3),
                                worker_pids=sorted(pids), status="passed",
                                failure=report.get("failure", {}).get("error")))
    print(json.dumps(dict(status="passed", synthetic=True, scenarios=results), indent=2))


if __name__ == "__main__":
    if os.environ.get("HEARLO_TEST_WORKER_SCENARIO"):
        fake_worker()
    else:
        main()
