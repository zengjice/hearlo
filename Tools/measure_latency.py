"""Paired measurement or short direct diagnosis; both require --allow-microphone."""
import argparse
from concurrent.futures import Future
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
import latency_measurement as meter
import latency_diagnostics

ROOT = Path(__file__).resolve().parents[1]
CAPTURE_PROBE = ROOT / 'build/latency-measurement-debug/HearloLatencyProbe.app/Contents/MacOS/HearloLatencyProbe'
TAP_PROBE = ROOT / 'build/s0-candidate-20261017/HearloAudioProbe.app/Contents/MacOS/HearloAudioProbe'


def stimulus(rate, count=20):
    if rate not in (44100, 48000) or not 1 <= count <= 20:
        raise ValueError('Unsupported rate or marker count')
    markers = [{'marker_id': i, 'frame': round((1 + 1.5 * i) * rate)} for i in range(count)]
    samples = np.zeros(markers[-1]['frame'] + round(1.6 * rate), dtype='<f4')
    for item in markers:
        reference = meter.marker(item['marker_id'], rate)
        start = item['frame']
        samples[start:start + len(reference)] = reference
    return samples, markers


def read_payload(stream):
    line = stream.readline(8 * 1024**2 + 1)
    if not line.endswith(b'\n') or len(line) > 8 * 1024**2:
        raise ValueError('Missing or oversized capture metadata')
    try:
        header = json.loads(line)
    except (ValueError, UnicodeError):
        raise ValueError('Invalid capture metadata') from None
    count = header.get('sample_count')
    if header.get('schema') != 1 or header.get('capture_channels') != 1 or type(count) is not int or not 0 < count <= 45 * 48000:
        raise ValueError('Unsupported or oversized capture payload')
    payload = bytearray(count * 4)
    view = memoryview(payload)
    position = 0
    while position < len(payload):
        received = stream.readinto(view[position:])
        if not received:
            raise ValueError('Truncated capture payload')
        position += received
    if stream.read(1):
        raise ValueError('Unexpected trailing capture bytes')
    samples = np.frombuffer(payload, dtype='<f4')
    if not np.isfinite(samples).all():
        raise ValueError('Capture contains nonfinite samples')
    return header, samples


def background(function, *args):
    future = Future()
    def run():
        try: future.set_result(function(*args))
        except BaseException as error: future.set_exception(error)
    threading.Thread(target=run, daemon=True).start()
    return future


class Events:
    def __init__(self, stream):
        self.pending = queue.Queue()
        self.rows = []
        def read():
            count = 0
            while True:
                line = stream.readline(65537)
                if not line: return
                count += 1
                if len(line) > 65536 or count > 2000:
                    raise ValueError('Measurement control log exceeds its bound')
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(row.get('event'), str):
                    raise ValueError('Invalid measurement control event')
                self.pending.put(row)
        self.reader = background(read)

    def drain(self):
        if self.reader.done(): self.reader.result()
        while True:
            try: row = self.pending.get_nowait()
            except queue.Empty: break
            self.rows.append(row)
            if row['event'] in ('error', 'watchdog_bypass', 'route_rebuild'):
                raise RuntimeError('Measurement child failed: ' + row['event'] + ': ' + row.get('message', row.get('reason', '')))
            if row['event'] in ('progress', 'finished') and (
                    row.get('layout_errors', 0) or row.get('format_changed', False) or row.get('playback', {}).get('fault', 0)):
                raise RuntimeError('Tap reported a layout, format or playback failure')
        return self.rows


def stop(child):
    """Let the supervisor stop its child; kill the owned group only on timeout."""
    if child is None or child.poll() is not None: return
    try: child.terminate()
    except ProcessLookupError:
        child.wait(timeout=2)
        return
    try: child.wait(timeout=2)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait(timeout=3)


def await_event(child, events, predicate, seconds):
    end = time.monotonic() + seconds
    while True:
        rows = events.drain()
        if predicate(rows): return
        if child.poll() is not None: raise RuntimeError('Measurement child exited before becoming ready')
        if time.monotonic() >= end: raise TimeoutError('Measurement child did not become ready')
        time.sleep(.02)


def analyze(header, samples, markers, expected_frames):
    if header.get('format_changed') is not False or header.get('defaults_unchanged') is not True:
        raise ValueError('Device configuration was not stable')
    if header.get('signal_frames') != expected_frames or header.get('selected_input_channel') != 0:
        raise ValueError('Unexpected stimulus length or capture channel')
    rate, timebase = header['sample_rate'], header['timebase']
    capture = meter.BlockTimeline(header['input_blocks'], len(samples), rate, timebase)
    source = meter.BlockTimeline(header['output_blocks'], header['output_frame_count'], rate, timebase)
    start = header['source_start_frame']
    if type(start) is not int or start < 0 or start + expected_frames > source.frames:
        raise ValueError('Source did not play the complete stimulus')
    if any(header[key]['sample_rate'] != rate for key in ('capture', 'source')):
        raise ValueError('Device rates disagree with the capture header')
    measured = meter.measure_recording(samples, markers, capture, source, start)
    return {'markers': measured,
            'input_levels': meter.signal_levels(samples),
            'signal_diagnostics': latency_diagnostics.recording_diagnostics(samples, measured, capture),
            'input_clock': capture.diagnostics, 'output_clock': source.diagnostics,
            'configuration': {k: header[k] for k in ('capture', 'source', 'sample_rate', 'selected_input_channel')},
            'source_start_frame': start, 'capture_frames': len(samples)}


def run_phase(args, phase, signal_path, markers, frame_count):
    command = [str(args.capture_probe), 'measure', '--input', args.input, '--output', args.output,
               '--stimulus', str(signal_path), '--allow-microphone']
    child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             start_new_session=True, cwd=ROOT)
    events = Events(child.stderr)
    payload = background(read_payload, child.stdout)
    tap = None
    tap_events = None
    tap_stderr = None
    try:
        await_event(child, events, lambda rows: any(r['event'] == 'source_ready' and r['pid'] == child.pid for r in rows), 50)
        if phase == 'processed':
            tap = subprocess.Popen([sys.executable, str(ROOT / 'Tools/probe_watchdog.py'), '--probe', str(args.tap_probe),
                '--source-pid', str(child.pid), '--output', args.output, '--seconds', '45', '--stall-ms', '500'],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True, cwd=ROOT)
            tap_events = Events(tap.stdout)
            tap_stderr = background(tap.stderr.read, 65537)
            await_event(tap, tap_events, lambda rows: any(r['event'] == 'progress' and r['frames'] > 0 for r in rows), 6)
        child.stdin.write(b'GO\n'); child.stdin.flush()
        end = time.monotonic() + 46
        while child.poll() is None:
            events.drain()
            if payload.done() and payload.exception(): raise payload.exception()
            if tap:
                tap_events.drain()
                if tap.poll() is not None: raise RuntimeError('Tap stopped before capture completed')
            if time.monotonic() >= end: raise TimeoutError('Capture exceeded its bounded duration')
            time.sleep(.02)
        if child.returncode != 0:
            events.reader.result(timeout=2); events.drain()
            raise RuntimeError('Capture probe exited with code ' + str(child.returncode))
        stop(tap)
        if tap:
            tap_events.reader.result(timeout=2)
            rows = tap_events.drain()
            diagnostics = tap_stderr.result(timeout=2)
            if tap.returncode != 0 or diagnostics:
                final = [r for r in rows if r['event'] == 'watchdog_finished']
                raise RuntimeError(f'Tap supervisor exit={tap.returncode}, stderr bytes={len(diagnostics)}, teardown={final}')
            if not any(r['event'] == 'watchdog_finished' and r['child_exit_code'] == 0 for r in rows):
                raise RuntimeError('Tap teardown was not confirmed')
            if not any(r['event'] == 'progress' and r['nonzero_input_frames'] > 0 and r['nonzero_output_frames'] > 0 for r in rows):
                raise RuntimeError('Tap did not forward nonzero test audio')
        events.reader.result(timeout=2); events.drain()
        header, samples = payload.result(timeout=2)
        try: result = analyze(header, samples, markers, frame_count)
        finally: samples.fill(0)
        result.update(phase=phase, capture_exit_code=child.returncode, tap_exit_code=tap.returncode if tap else None,
                      tap_progress_events=sum(r['event'] == 'progress' for r in tap_events.rows) if tap else 0)
        return result
    finally:
        stop(tap); stop(child)
        for process in (tap, child):
            if process:
                for stream in (process.stdin, process.stdout, process.stderr):
                    if stream: stream.close()


def inspect(args):
    result = subprocess.run([str(args.capture_probe), 'inspect', '--input', args.input, '--output', args.output],
                            capture_output=True, timeout=10, check=False)
    if result.returncode:
        raise RuntimeError(result.stderr.decode('utf-8', errors='replace').strip())
    value = json.loads(result.stdout)
    if value.get('audio_started') is not False: raise ValueError('Inspection unexpectedly started audio')
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('inspect', 'diagnose', 'run'))
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--capture-probe', type=Path, default=CAPTURE_PROBE)
    parser.add_argument('--tap-probe', type=Path, default=TAP_PROBE)
    parser.add_argument('--allow-microphone', action='store_true')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    if args.mode != 'inspect' and (not args.allow_microphone or args.report is None):
        parser.error('run/diagnose require explicit --allow-microphone and a new --report path')
    if args.mode == 'inspect' and (args.allow_microphone or args.report):
        parser.error('inspect does not accept capture options')
    args.capture_probe = args.capture_probe.resolve(strict=True)
    state = inspect(args)
    if args.mode == 'inspect':
        print(json.dumps(state, ensure_ascii=False)); return 0
    if args.mode == 'run':
        args.tap_probe = args.tap_probe.resolve(strict=True)
    samples, markers = stimulus(state['input']['sample_rate'], 3 if args.mode == 'diagnose' else 20)
    report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'scope': 'Own generated source, explicit physical output, fixed 100ms Tap buffer',
              'inspection': state, 'markers': markers, 'stimulus_sha256': hashlib.sha256(samples.tobytes()).hexdigest(),
              'phases': {}, 'microphone_requested': True, 'recorded_audio_on_disk': False,
              'physical_latency_verified': False, 'mvp_latency_qualified': False}
    if args.mode == 'diagnose':
        report['scope'] = 'Three own generated markers, direct output only; diagnostic capture, not latency qualification'
    def interrupt(_signal, _frame): raise KeyboardInterrupt('Measurement interrupted')
    signal.signal(signal.SIGTERM, interrupt)
    with args.report.open('x') as report_file:
        try:
            with tempfile.TemporaryDirectory(prefix='hearlo-latency-') as temporary:
                path = Path(temporary) / 'generated-stimulus.f32'
                samples.tofile(path)
                for phase in (('direct',) if args.mode == 'diagnose' else ('direct', 'processed')):
                    report['phases'][phase] = run_phase(args, phase, path, markers, len(samples))
                    if any(row['status'] != 'ok' for row in report['phases'][phase]['markers']): break
            phases = report['phases']
            if 'processed' in phases and phases['direct']['configuration'] != phases['processed']['configuration']:
                raise ValueError('Direct and processed device configurations differ')
            if args.mode == 'diagnose':
                report['status'] = 'diagnostic_capture_complete'
            else:
                report['comparison'] = meter.summarize_pairs([m['marker_id'] for m in markers],
                    phases['direct']['markers'], phases.get('processed', {}).get('markers', []))
                report['status'] = 'measured_owned_source' if report['comparison']['complete'] else 'invalid_markers'
        except (Exception, KeyboardInterrupt) as error:
            report.update(status='failed', error=str(error))
        finally:
            json.dump(report, report_file, ensure_ascii=False, indent=2, allow_nan=False); report_file.write('\n')
    print(json.dumps({'status': report['status'], 'report': str(args.report), 'mvp_latency_qualified': False}))
    return 0 if report['status'] in ('measured_owned_source', 'diagnostic_capture_complete') else 1


if __name__ == '__main__':
    sys.exit(main())
