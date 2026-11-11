"""Saved route validation and native restoration with owned synthetic processes."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import plistlib
import select
import signal
import subprocess
import sys
import tempfile
import threading
import time


def fake_worker():
    root = Path(os.environ["HEARLO_RESTORE_ROOT"])
    scenario = os.environ["HEARLO_RESTORE_CASE"]
    args = sys.argv[1:]
    options = dict(zip(args[1::2], args[2::2]))
    with (root / "children.jsonl").open("a") as f:
        f.write(json.dumps(dict(pid=os.getpid(), mode=args[0], output=options["--output"],
                               strength=options.get("--processing-strength"))) + "\n")
    if args[0] == "output-restore":
        if scenario == "query_timeout": time.sleep(10)
        if scenario in ("cancel", "fallback_cancel"): time.sleep(.4)
        if scenario == "missing_output": sys.exit(1)
        fallback = scenario.startswith("fallback_") or scenario == "preferred_return" and not (root / "preferred-returned").exists()
        print(json.dumps(dict(event="output_restore", state="accepted", audio_started=False,
            preferred_output_uid="wrong" if scenario == "fallback_wrong_uid" else options["--output"],
            used_fallback=1 if scenario == "fallback_numeric_flag" else False if scenario == "fallback_mismatch" else fallback,
            output_uid="DefaultOutput" if fallback else options["--output"])), flush=True)
        return
    assert args[0] == "tap" and options["--processing-enabled"] == "0"
    assert options["--processing-strength"] == (scenario if scenario in ("strong", "mute") else "gentle")
    lock = open(options["--route-lock"], "a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    def emit(event, **values):
        print(json.dumps(dict(event=event, stream_epoch=1, **values)), flush=True)
    def finish(*_):
        emit("finished")
        sys.exit(0)
    signal.signal(signal.SIGTERM, finish)
    if scenario in ("worker_failure", "fallback_start_failure"):
        emit("error", message="Injected restore worker startup failure")
        return
    if scenario == "fallback_start_hang": time.sleep(10)
    emit("route_prepared"); emit("started")
    frames = 0
    while True:
        if int(options["--owner-pid"]) != os.getppid(): finish()
        if select.select([sys.stdin], [], [], .05)[0]:
            if not sys.stdin.readline(): finish()
        frames += 4800
        emit("progress", frames=frames, layout_errors=0, nonzero_input_frames=frames,
             analysis={"detector": {"state": "disabled", "requests": 0, "applied_control_revision": 1}})
        if scenario == "fallback_lost_again" and frames >= 96000:
            emit("error", code="output_unavailable", message="Restored default output disappeared")
            return


def ready(child):
    assert select.select([child.stdout], [], [], 6)[0], "No ready event"
    result = json.loads(child.stdout.readline())
    assert result["event"] == "ready", result
    return result


def main():
    probe = str(Path(sys.argv[1]).resolve())
    with tempfile.TemporaryDirectory(prefix="hearlo-restore-worker-") as directory:
        root = Path(directory)
        worker = root / "worker"
        worker.write_text("#!" + sys.executable + "\n" + Path(__file__).read_text())
        worker.chmod(0o700)
        # Prepare the synthetic executable before testing the native two-second deadline.
        env = dict(os.environ, HEARLO_RESTORE_ROOT=directory, HEARLO_RESTORE_CASE="restore")
        prepared = subprocess.run([str(worker), "output-restore", "--output", "TestOutput"],
                                  env=env, capture_output=True, text=True, timeout=10)
        assert prepared.returncode == 0 and json.loads(prepared.stdout)["state"] == "accepted"
        run_scenarios(probe, worker)


def run_scenarios(probe, worker):
    reports = []
    for scenario in ["missing", "disabled", "malformed", "future_schema", "boolean_schema", "numeric_enabled",
                     "oversize", "missing_app", "missing_output", "query_timeout", "cancel", "locked",
                     "released", "restore", "worker_failure", "restart", "fallback_restore", "fallback_wrong_uid",
                     "fallback_numeric_flag", "fallback_mismatch", "fallback_cancel", "fallback_locked",
                     "fallback_released", "fallback_start_failure", "fallback_start_hang", "fallback_lost_again",
                     "preferred_return", "gentle", "strong", "mute", "invalid_strength", "numeric_strength", "null_strength"]:
        with tempfile.TemporaryDirectory(prefix="hearlo-restore-") as directory:
            root = Path(directory)
            app = root / "Fixture.app"
            (app / "Contents/MacOS").mkdir(parents=True)
            (app / "Contents/Info.plist").write_bytes(plistlib.dumps({
                "CFBundleIdentifier": "com.gravtice.hearlo.tests.restore", "CFBundleExecutable": "fixture",
                "CFBundlePackageType": "APPL"}))
            (app / "Contents/MacOS/fixture").write_text("#!/bin/sh\nexit 0\n")
            (app / "Contents/MacOS/fixture").chmod(0o700)
            config = dict(schemaVersion=1, application=str(app), outputUID="TestOutput", routingEnabled=True)
            if scenario in ("gentle", "strong", "mute"): config["strength"] = scenario
            if scenario == "invalid_strength": config["strength"] = "aggressive"
            if scenario == "numeric_strength": config["strength"] = 1
            if scenario == "null_strength": config["strength"] = None
            if scenario == "disabled": config["routingEnabled"] = False
            if scenario == "future_schema": config["schemaVersion"] = 2
            if scenario == "boolean_schema": config["schemaVersion"] = True
            if scenario == "numeric_enabled": config["routingEnabled"] = 1
            if scenario == "missing_app": config["application"] = str(root / "Missing.app")
            content = json.dumps(config)
            if scenario == "malformed": content = "{"
            if scenario == "oversize": content += " " * 9000
            settings = root / "route.json"
            if scenario != "missing": settings.write_text(content)
            digest = hashlib.sha256(settings.read_bytes()).hexdigest() if settings.exists() else None
            env = dict(os.environ, HEARLO_RESTORE_ROOT=directory, HEARLO_RESTORE_CASE=scenario)
            holder = None
            release = None
            if scenario in ("locked", "released", "fallback_locked", "fallback_released"):
                holder = (root / "route.lock").open("a+")
                fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if scenario in ("released", "fallback_released"):
                    release = threading.Timer(.4, holder.close)
                    release.start()
            try:
                if scenario in ("restart", "preferred_return"):
                    first = subprocess.Popen([probe, str(worker), str(settings), "serve"], env=env,
                                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                    try:
                        before = ready(first)
                        if scenario == "preferred_return":
                            assert before["state"]["preferred_output_uid"] == "TestOutput"
                            assert before["state"]["output_uid"] == "DefaultOutput"
                            first.stdin.write("stop\n"); first.stdin.flush()
                            first.communicate(timeout=3)
                            assert first.returncode == 0
                            (root / "preferred-returned").touch()
                    finally:
                        if first.poll() is None: first.kill()
                        first.communicate(timeout=3)
                    result = subprocess.run([probe, str(worker), str(settings), "restore"], env=env,
                                            capture_output=True, text=True, timeout=9)
                else:
                    mode = "idle" if scenario in ("missing", "disabled") else "cancel" if scenario in ("cancel", "fallback_cancel") else (
                        "restore" if scenario in ("restore", "released", "fallback_restore", "fallback_released", "gentle", "strong", "mute") else "failure")
                    result = subprocess.run([probe, str(worker), str(settings), mode], env=env,
                                            capture_output=True, text=True, timeout=9)
                value = json.loads(result.stdout)
                assert result.returncode == 0 and value["status"] == "passed", (scenario, value, result.stderr)
                if scenario in ("restart", "preferred_return"): assert before["state"]["worker_pid"] != value["ready"]["worker_pid"]
                if scenario in ("restore", "released", "restart", "preferred_return", "fallback_restore", "fallback_released", "gentle", "strong", "mute"):
                    assert value["ready"]["preferred_output_uid"] == "TestOutput"
                    assert value["ready"]["output_uid"] == ("DefaultOutput" if scenario.startswith("fallback_") else "TestOutput")
                    assert value["ready"]["processing_strength"] == (scenario if scenario in ("strong", "mute") else "gentle")
                    assert value["ready"]["processing_requested"] is False
                if scenario in ("missing", "disabled", "cancel", "fallback_cancel"): assert value["terminal"]["phase"] == "stopped"
                assert (hashlib.sha256(settings.read_bytes()).hexdigest() if settings.exists() else None) == digest
            finally:
                if release: release.join()
                if holder and not holder.closed: holder.close()
            children_file = root / "children.jsonl"
            children = [json.loads(line) for line in children_file.read_text().splitlines()] if children_file.exists() else []
            if scenario in ("invalid_strength", "numeric_strength", "null_strength"):
                assert not children, "Invalid strength must be rejected before launching an audio worker or output query"
            assert not any(child["mode"] == "output-fallback" for child in children), "Restoration must not start another fallback attempt"
            for child in children:
                try: os.kill(child["pid"], 0)
                except ProcessLookupError: pass
                else: raise AssertionError((scenario, "Owned worker/query survived", child))
            reports.append(dict(scenario=scenario, status="passed", children=children,
                                preferred_output=value["ready"]["preferred_output_uid"], effective_output=value["ready"]["output_uid"],
                                ready_observed_ms=value["ready_observed_ms"]))
    print(json.dumps(dict(status="passed", synthetic=True, scenarios=reports), indent=2))


if __name__ == "__main__":
    if os.environ.get("HEARLO_RESTORE_CASE"): fake_worker()
    else: main()
