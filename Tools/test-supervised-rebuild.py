#!/usr/bin/env python3
"""Test owned generated-tone routes and watchdog cleanup after route recreation."""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

spec = spec_from_file_location('tap_lifecycle', Path(__file__).with_name('test-tap-lifecycle.py'))
lifecycle = module_from_spec(spec)
spec.loader.exec_module(lifecycle)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--probe', type=Path, required=True)
    parser.add_argument('--source-probe', type=Path, default=Path('build/local/HearloAudioProbe.app/Contents/MacOS/HearloAudioProbe'))
    parser.add_argument('--output', default='BuiltInSpeakerDevice')
    parser.add_argument('--trials', type=int, default=20)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists() or not 1 <= args.trials <= 20:
        parser.error('Use a new report path and 1–20 suspended-route trials')
    probe, source_probe = args.probe.resolve(strict=True), args.source_probe.resolve(strict=True)
    watchdog = Path(__file__).with_name('probe_watchdog.py')
    report = {
        'scope': 'Owned -40dBFS tone, explicit PID and output. Healthy supervised rebuilds and SIGSTOP after confirmed second-route audio; Core Audio mute logs, not acoustic recovery.',
        'trials': [], 'output_uid': args.output,
        'source_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in [probe, source_probe, watchdog, Path(__file__), Path(spec.origin)]},
        'recorded_audio': False, 'acoustic_recovery_verified': False,
        'physical_latency_verified': False, 'real_core_audio_api_hang_injected': False,
    }
    source = supervisor = log = None
    try:
        log = subprocess.Popen(['/usr/bin/log', 'stream', '--style', 'ndjson', '--level', 'default',
            '--predicate', 'process == "coreaudiod" AND eventMessage CONTAINS "Hearlo S0 PID"'],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        logs = lifecycle.Events(log)
        time.sleep(.5)
        if log.poll() is not None:
            raise RuntimeError('Core Audio lifecycle log reader failed')
        source = subprocess.Popen([str(source_probe), 'tone', '--seconds', str(args.trials * 8 + 60),
            '--output', args.output], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        source_events = lifecycle.Events(source)
        report['source_started'] = source_events.wait(lambda e: e.get('event') == 'started')
        for index, mode in enumerate(['requested', 'playback-deadline'] + ['suspend_after_rebuild'] * args.trials):
            command = [sys.executable, str(watchdog), '--probe', str(probe), '--source-pid', str(source.pid),
                       '--seconds', '10' if mode == 'suspend_after_rebuild' else '4',
                       '--stall-ms', '500', '--rebuilds', '1', '--output', args.output]
            command += ['--playback-stall-ms', '500'] if mode == 'playback-deadline' else ['--rebuild-after-ms', '1000']
            row = {'index': index, 'mode': mode, 'command': command, 'passed': False}
            report['trials'].append(row)
            if mode != 'suspend_after_rebuild':
                result = subprocess.run(command, capture_output=True, text=True, timeout=12)
                events = [json.loads(s) for s in result.stdout.splitlines() if s.startswith('{')]
                row.update(exit_code=result.returncode, events=events, stderr=result.stderr)
                starts = [e for e in events if e.get('event') == 'watchdog_started']
                if result.returncode or [e['stream_epoch'] for e in starts] != [1, 2]:
                    raise RuntimeError('Healthy route recreation was not accepted by the supervisor')
                if events[-1].get('event') != 'watchdog_finished' or events[-1]['child_exit_code'] != 0:
                    raise RuntimeError('Supervised probe did not finish cleanly')
                for epoch in [1, 2]:
                    if not any(e.get('event') == 'progress' and e.get('stream_epoch') == epoch and
                               e.get('nonzero_output_frames', 0) > 0 and not e['layout_errors']
                               for e in events):
                        raise RuntimeError('Each route must forward nonzero generated audio')
                audio_pid = starts[0]['child_pid']
                actions = ['AddMuter', 'RemoveMuter', 'AddMuter', 'RemoveMuter']
                row['mute_events'] = [lifecycle.log_event(logs, audio_pid, action) for action in actions]
            else:
                supervisor = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                events = lifecycle.Events(supervisor)
                started = events.wait(lambda e: e.get('event') == 'watchdog_started' and e.get('stream_epoch') == 2)
                audio_pid = started['child_pid']
                row['second_route_started'] = started
                row['valid_audio_before_fault'] = events.wait(lambda e: e.get('event') == 'progress' and
                    e.get('stream_epoch') == 2 and e.get('nonzero_output_frames', 0) > 0)
                progress = row['valid_audio_before_fault']
                if progress['layout_errors'] or progress['playback']['fault'] or not progress['nonzero_input_frames']:
                    raise RuntimeError('Second route was unhealthy before suspension')
                row['mute_events_before_fault'] = [lifecycle.log_event(logs, audio_pid, action)
                                                   for action in ['AddMuter', 'RemoveMuter', 'AddMuter']]
                sent = datetime.now(timezone.utc)
                monotonic_sent = time.monotonic()
                os.kill(audio_pid, signal.SIGSTOP)
                row['suspend_timestamp'] = sent.isoformat()
                bypass = events.wait(lambda e: e.get('event') == 'watchdog_bypass', timeout=3)
                row['signal_to_watchdog_receipt_ms'] = (time.monotonic() - monotonic_sent) * 1000
                row['watchdog_bypass'] = bypass
                if (bypass['reason'] != 'callback_progress_timeout' or bypass['stream_epoch'] != 2 or
                        bypass['phase'] != 'running' or bypass['child_exit_code'] != -signal.SIGKILL):
                    raise RuntimeError('Supervisor did not kill its suspended second-route child')
                removed = lifecycle.log_event(logs, audio_pid, 'RemoveMuter')
                row['mute_removed_event'] = removed
                timestamp = datetime.strptime(removed['timestamp'], '%Y-%m-%d %H:%M:%S.%f%z')
                row['signal_to_mute_remove_log_ms'] = (timestamp - sent).total_seconds() * 1000
                if not 0 <= row['signal_to_mute_remove_log_ms'] <= 2000:
                    raise RuntimeError('Mute cleanup log missed the experimental deadline or clock moved')
                supervisor.wait(timeout=5)
                row['supervisor_cleanup'] = lifecycle.finish(supervisor)
                row['dropped_probe_events'] = events.dropped
                if row['supervisor_cleanup']['exit_code'] != 2 or events.dropped:
                    raise RuntimeError('Supervisor exit or event accounting is invalid')
                supervisor = None
            row['source_still_running'] = source.poll() is None
            if not row['source_still_running']:
                raise RuntimeError('Generated source stopped unexpectedly')
            row['passed'] = True
            print(json.dumps({'trial': index, 'mode': mode, 'passed': True}), flush=True)
        report['result'] = 'passed'
    except Exception as error:
        report.update(result='failed', error=str(error))
    finally:
        if supervisor is not None:
            report['failed_supervisor_cleanup'] = lifecycle.finish(supervisor)
        if source is not None:
            report['source_cleanup'] = lifecycle.finish(source)
            if report['source_cleanup']['exit_code']:
                report.update(result='failed', source_error='Generated source did not stop cleanly')
        if log is not None:
            report['log_cleanup'] = lifecycle.finish(log)
            report['dropped_log_events'] = logs.dropped
            if logs.dropped:
                report.update(result='failed', log_error='Lifecycle log queue overflow')
        times = sorted(r['signal_to_mute_remove_log_ms'] for r in report['trials']
                       if r['passed'] and r['mode'] == 'suspend_after_rebuild')
        if times:
            report['sigstop_to_mute_log_ms'] = {'count': len(times),
                'p95_nearest_rank': times[math.ceil(.95 * len(times)) - 1], 'max': times[-1]}
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'result': report['result'], 'acoustic_recovery_verified': False}), flush=True)
    return 0 if report['result'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
