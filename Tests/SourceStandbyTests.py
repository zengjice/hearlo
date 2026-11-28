"""Keep the real recovery worker responsive during a blocked Core Audio query."""
import json
import os
from pathlib import Path
import plistlib
import select
import subprocess
import sys
import tempfile
import time


def run_fixture(probe, app, stop_while_blocked):
    with subprocess.Popen([probe, "--standby-fixture", str(app)], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as worker:
        started = time.monotonic()
        output = bytearray()
        stop_at = None
        try:
            while worker.poll() is None and time.monotonic() - started < 4:
                if stop_while_blocked and stop_at is None and time.monotonic() - started > .5:
                    worker.terminate()
                    stop_at = time.monotonic()
                try:
                    # Pause can arrive as the UI lease expires while Core Audio is blocked.
                    worker.stdin.write(b"ping\npause\n" if not output else b"ping\n")
                    worker.stdin.flush()
                except BrokenPipeError:
                    break
                if select.select([worker.stdout], [], [], .08)[0]:
                    output.extend(os.read(worker.stdout.fileno(), 4096))
            rest, stderr = worker.communicate(timeout=1)
        finally:
            if worker.poll() is None:
                worker.kill()
                worker.wait()
        events = [json.loads(line) for line in (bytes(output) + rest).splitlines()]
        assert worker.returncode == 0, (worker.returncode, events, stderr)
        assert not events[-1]["processing_enabled"], events
        observations = events[:-1]
        assert observations and all(event["event"] == "source_observed" for event in observations), events
        if stop_while_blocked:
            assert stop_at is not None and time.monotonic() - stop_at < .6, events
            assert events[-1]["event"] == "fixture_stopped", events
        else:
            assert max(event.get("source_scan_pending_ms", 0) for event in observations) >= 1000, events
            assert events[-1]["event"] == "fixture_ready", events
            assert all(event["source_activity"]["state"] == "unknown" for event in observations[:-1]), events
            assert observations[-1]["source_activity"]["state"] == "playing", events


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="hearlo-standby-test-") as directory:
        app = Path(directory) / "Fixture.app"
        executable = app / "Contents/MacOS/fixture"
        executable.parent.mkdir(parents=True)
        executable.write_text("#!/bin/sh\nexit 0\n")
        executable.chmod(0o700)
        (app / "Contents/Info.plist").write_bytes(plistlib.dumps({
            "CFBundleIdentifier": "com.gravtice.hearlo.test.standby", "CFBundleExecutable": "fixture", "CFBundlePackageType": "APPL"}))
        for stop in (False, True):
            run_fixture(sys.argv[1], app, stop)
    print("PASS: blocked Core Audio keeps heartbeat and stop responsive; only fresh playback starts routing")
