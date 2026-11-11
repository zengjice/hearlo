#!/usr/bin/env python3
"""Recreate selected-process routes using only a test tone created by this script."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

from importlib.util import module_from_spec, spec_from_file_location

spec = spec_from_file_location('tap_test', Path(__file__).with_name('test-process-tap.py'))
tap_test = module_from_spec(spec)
spec.loader.exec_module(tap_test)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--probe', type=Path, required=True)
    parser.add_argument('--source-probe', type=Path, default=Path('build/local/HearloAudioProbe.app/Contents/MacOS/HearloAudioProbe'))
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--output', help='Explicit output-only device UID; its nominal rate is not changed')
    parser.add_argument('--reason', choices=('requested', 'playback-deadline'), required=True)
    parser.add_argument('--trials', type=int, default=1)
    parser.add_argument('--seconds', type=float, default=4)
    args = parser.parse_args()
    if args.report.exists():
        parser.error('Preserve the existing report')
    if not 1 <= args.trials <= 20 or not 3 <= args.seconds <= 10:
        parser.error('Use 1–20 trials of 3–10 seconds')
    probe, source_probe = args.probe.resolve(strict=True), args.source_probe.resolve(strict=True)
    report = {'scope': 'Generated -40dBFS tone; explicit source PID; callback-level stop/recreate/recovery and epoch checks. Injected rebuild is not a real sample-rate change.',
              'reason': args.reason, 'requested_trials': args.trials, 'trials': [], 'output_uid': args.output,
              'recovery_clock': 'Control-thread fault detection to the next route first nonzero output callback; excludes fault-detection delay and physical playback.',
              'probe_sha256': hashlib.sha256(probe.read_bytes()).hexdigest(),
              'source_probe_sha256': hashlib.sha256(source_probe.read_bytes()).hexdigest(),
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'actual_rate_switch_verified': False, 'acoustic_recovery_verified': False,
              'physical_latency_verified': False, 'recorded_audio': False}
    output_args = ['--output', args.output] if args.output else []
    source_command = [str(source_probe), 'tone', '--seconds', str(args.trials * (args.seconds + 20) + 20)] + output_args
    report['source_command'] = source_command
    source = subprocess.Popen(source_command,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        report['source_started'] = tap_test.started_line(source)
        for trial in range(args.trials):
            command = [str(probe), 'tap', '--pid', str(source.pid), '--seconds', str(args.seconds),
                       '--metrics-ms', '100', '--analysis', '1', '--rebuilds', '1'] + output_args
            command += ['--rebuild-after-ms', '1000'] if args.reason == 'requested' else ['--playback-stall-ms', '500']
            start = time.monotonic()
            captured = subprocess.run(command, capture_output=True, text=True, timeout=args.seconds + 20)
            events = [json.loads(line) for line in captured.stdout.splitlines() if line.startswith('{')]
            record = {'trial': trial + 1, 'command': command, 'events': events, 'exit_code': captured.returncode,
                      'stderr': captured.stderr, 'wall_seconds': time.monotonic() - start}
            report['trials'].append(record)
            if captured.returncode or source.poll() is not None:
                raise RuntimeError('Route or generated source exited unsuccessfully')
            starts = [e for e in events if e.get('event') == 'started']
            finishes = [e for e in events if e.get('event') == 'finished']
            rebuilds = [e for e in events if e.get('event') == 'route_rebuild']
            if ([e.get('stream_epoch') for e in starts] != [1, 2] or
                    [e.get('stream_epoch') for e in finishes] != [1, 2] or len(rebuilds) != 1):
                raise RuntimeError('Expected exactly one recreation with a new stream epoch')
            transition = rebuilds[0]
            expected = 'injected_rebuild' if args.reason == 'requested' else 'playback_deadline'
            if (transition.get('reason') != expected or not transition.get('old_route_released') or
                    transition.get('previous_stream_epoch') != 1 or transition.get('next_stream_epoch') != 2 or
                    not events.index(finishes[0]) < events.index(transition) < events.index(starts[1])):
                raise RuntimeError('Old route teardown did not precede the next route')
            first, last = finishes
            if not first.get('nonzero_output_frames') or not first.get('nonzero_input_frames'):
                raise RuntimeError('The first route never forwarded valid audio')
            if args.reason == 'requested':
                if not first.get('rebuild_injected') or not first.get('format_changed') or first['playback']['fault']:
                    raise RuntimeError('Expected explicit recreation request without a playback fault')
            elif not first.get('playback_stall_injected') or first['playback']['fault'] != 3 or first['format_changed']:
                raise RuntimeError('Expected injected playback underflow')
            playback, analysis = last['playback'], last['analysis']
            if (last['layout_errors'] or last['format_changed'] or playback['fault'] or
                    not last['nonzero_output_frames'] or not last['nonzero_input_frames'] or
                    playback['captured_frames'] != last['frames'] or playback['played_frames'] != last['frames']):
                raise RuntimeError('New route did not resume healthy forwarding')
            if (analysis.get('stream_epoch') != 2 or analysis['mapping_errors'] or not analysis['mapped_chunks'] or
                    not analysis['nonzero_samples'] or analysis['offered_frames'] != playback['normalized_frames'] or
                    analysis['offered_frames'] != analysis['queued_frames'] + analysis['dropped_frames'] or
                    analysis['queued_frames'] != analysis['processed_frames'] + analysis['skipped_frames']):
                raise RuntimeError('New analysis timeline or frame accounting is invalid')
            if not 0 <= last['callback_recovery_ms'] <= 2000:
                raise RuntimeError('No nonzero output callback within the experimental recovery budget')
            record['callback_recovery_ms'] = last['callback_recovery_ms']
        report['result'] = 'passed'
    except Exception as error:
        report.update(result='failed', error=str(error))
    finally:
        if source.poll() is None:
            source.terminate()
        try:
            remaining, stderr = source.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            source.kill()
            remaining, stderr = source.communicate()
        report['source_exit_code'] = source.returncode
        report['source_events'] = [json.loads(line) for line in remaining.splitlines() if line.startswith('{')]
        report['source_stderr'] = stderr
        if source.returncode:
            report.update(result='failed', error='Generated source did not stop successfully')
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'result': report['result'], 'completed_trials': len(report['trials']),
                      'callback_recovery_ms': [r.get('callback_recovery_ms') for r in report['trials']],
                      'acoustic_recovery_verified': False}), flush=True)
    return 0 if report['result'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
