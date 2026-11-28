import json
import os
from pathlib import Path
import plistlib
import select
import shutil
import subprocess
import sys
import tempfile
import time
import wave

worker = Path(sys.argv[1]).resolve(strict=True)
resume_fixture = Path(sys.argv[2]).resolve(strict=True) if len(sys.argv) > 2 else None
with tempfile.TemporaryDirectory(prefix='hearlo-standby-') as folder:
    root = Path(folder)
    app = root / 'SilentFixture.app'
    executable = app / 'Contents/MacOS/fixture'
    executable.parent.mkdir(parents=True)
    executable.write_text('#!/bin/sh\nexit 0\n')
    executable.chmod(0o700)
    if resume_fixture:
        shutil.copy2(resume_fixture, executable)
    (app / 'Contents/Info.plist').write_bytes(plistlib.dumps({
        'CFBundleIdentifier': 'com.gravtice.hearlo.tests.recovery.silent',
        'CFBundleExecutable': executable.name,
        'CFBundlePackageType': 'APPL',
    }))
    process = subprocess.Popen([str(worker), 'tap', '--app', str(app), '--output', 'hearlo-test-output-does-not-exist',
        '--seconds', '0', '--metrics-ms', '100', '--acoustic-threshold', '0.8', '--control-stdin', '1',
        '--control-heartbeat', '1', '--processing-enabled', '0', '--owner-pid', str(os.getpid()),
        '--route-lock', str(root / 'route.lock'), '--wait-for-source', '1'],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    silence = root / 'silence.wav'
    with wave.open(str(silence), 'wb') as stream:
        stream.setparams((2, 2, 48000, 0, 'NONE', 'not compressed'))
        stream.writeframes(bytes(48000 * 2 * 2))
    source = None
    events = bytearray()
    try:
        start = time.monotonic()
        until = start + (6 if resume_fixture else 3)
        while time.monotonic() < until and process.poll() is None:
            if resume_fixture and source is None and time.monotonic() - start >= 1.5:
                source = subprocess.Popen([str(executable), str(silence)], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            try:
                os.write(process.stdin.fileno(), b'ping\n')
            except BrokenPipeError:
                break
            if select.select([process.stdout], [], [], 0.08)[0]:
                events.extend(os.read(process.stdout.fileno(), 4096))
                time.sleep(0.02)
        if process.poll() is None:
            process.terminate()
        remainder, stderr = process.communicate(timeout=1.5)
        events.extend(remainder)
    finally:
        if source is not None:
            if source.poll() is None:
                source.terminate()
            source.communicate(timeout=2)
        if process.poll() is None:
            process.kill()
            process.wait(timeout=2)
    result = [json.loads(line) for line in events.splitlines()]
    if resume_fixture:
        assert process.returncode == 1 and len(result) >= 4, (process.returncode, result, stderr)
        assert result[-1]['event'] == 'error' and result[-1]['code'] == 'output_unavailable', result
        assert result[-2]['event'] == 'source_observed' and result[-2]['source_activity']['state'] == 'playing', result
        assert all(event['event'] == 'source_observed' and event['source_activity']['state'] in ('idle', 'unknown') for event in result[:-2]), result
        print(json.dumps({'idle_observations': len(result) - 2, 'selected_playback_confirmed': True,
                          'attempted_open_after_playback': True, 'invalid_output_rejected': True}))
        sys.exit(0)
    assert process.returncode == 0 and len(result) >= 5, (process.returncode, result, stderr)
    assert any(event['source_activity']['state'] == 'idle' for event in result), result
    assert all(event['event'] == 'source_observed' and event['source_activity']['state'] in ('idle', 'unknown') for event in result), result
    print(json.dumps({'observations': len(result), 'routes_opened': 0, 'clean_stop': True, 'seconds_waited': 3}))
