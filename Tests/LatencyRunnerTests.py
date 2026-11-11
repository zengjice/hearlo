"""Pipe/protocol/process integration using generated fixtures, never audio devices."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'Tools'))
import measure_latency as runner


class LatencyRunnerTests(unittest.TestCase):
    def fixtures(self, directory, behavior='valid'):
        source = directory / 'source'
        tap = directory / 'tap'
        state = directory / 'tap-active'
        source.write_text('#!' + sys.executable + '\n' + textwrap.dedent(f'''
            import json, os, pathlib, sys, time
            import numpy as np
            state = pathlib.Path({str(state)!r})
            directory = pathlib.Path({str(directory)!r})
            args = sys.argv[1:]
            def option(key): return args[args.index(key) + 1]
            def emit(value, stream=sys.stderr):
                print(json.dumps(value), file=stream, flush=True)
            config = lambda uid, channels: {{'uid':uid, 'id':channels, 'sample_rate':48000, 'channels':channels, 'quantum':480}}
            capture = config(option('--input'), 1)
            output = config(option('--output'), 2)
            if args[0] == 'inspect':
                emit({{'audio_started':False, 'input':capture, 'output':output}}, sys.stdout)
                sys.exit(0)
            (directory / 'source-pid').write_text(str(os.getpid()))
            emit({{'event':'source_ready', 'pid':os.getpid()}})
            assert sys.stdin.buffer.read(3) == b'GO\\n'
            emit({{'event':'capture_started'}})
            if {behavior!r} == 'fail' or ({behavior!r} == 'fail_processed' and state.exists()):
                emit({{'event':'error', 'message':'injected capture failure'}})
                time.sleep(60)
                sys.exit(1)
            signal = np.fromfile(option('--stimulus'), dtype='<f4')
            if {behavior!r} == 'silent': signal.fill(0)
            start = 4800
            count = ((start + len(signal) + 959) // 480) * 480
            offset = start + (8160 if state.exists() else 3360)
            pcm = np.zeros(count, dtype='<f4')
            pcm[offset:] = signal[:count - offset]
            if {behavior!r} == 'low_frequency_noise':
                pcm += .03 * np.sin(2 * np.pi * 100 * np.arange(count) / 48000)
            origin = 2**60 + 50000
            blocks = [[i, 480, 123456.5 + i, origin + round(i * 1e9 / 48000)] for i in range(0, count, 480)]
            header = {{'schema':1, 'sample_count':count, 'capture_channels':1, 'sample_rate':48000,
                'capture':capture, 'source':output, 'timebase':[1,1], 'source_start_frame':start,
                'signal_frames':len(signal), 'selected_input_channel':0, 'output_frame_count':count,
                'defaults_unchanged':True, 'format_changed':False, 'input_blocks':blocks, 'output_blocks':blocks}}
            time.sleep(.35)
            emit(header, sys.stdout)
            payload = pcm.tobytes()
            sys.stdout.buffer.write(payload[:-4] if {behavior!r} == 'truncated' else payload)
            sys.stdout.buffer.flush()
        '''))
        tap.write_text('#!' + sys.executable + '\n' + textwrap.dedent(f'''
            import json, os, pathlib, signal, time
            directory = pathlib.Path({str(directory)!r})
            (directory / 'tap-pid').write_text(str(os.getpid()))
            pathlib.Path({str(state)!r}).touch()
            stopped = False
            def stop(*_):
                global stopped
                stopped = True
            signal.signal(signal.SIGTERM, stop)
            def emit(value): print(json.dumps(value), flush=True)
            emit({{'event':'started', 'stream_epoch':1}})
            frames = 0
            while not stopped:
                frames += 480
                emit({{'event':'progress', 'stream_epoch':1, 'frames':frames, 'layout_errors':0,
                    'nonzero_input_frames':frames, 'nonzero_output_frames':frames, 'playback':{{'fault':0}}}})
                time.sleep(.02)
            emit({{'event':'finished', 'stream_epoch':1}})
        '''))
        source.chmod(0o700); tap.chmod(0o700)
        return source, tap

    def invoke(self, directory, source, tap, allow=True, mode='run'):
        command = [sys.executable, str(ROOT / 'Tools/measure_latency.py'), mode,
            '--input', 'fixture-microphone', '--output', 'fixture-speaker',
            '--capture-probe', str(source), '--tap-probe', str(tap), '--report', str(directory / 'report.json')]
        if allow: command.append('--allow-microphone')
        return subprocess.run(command, capture_output=True, timeout=15)

    def assert_children_reaped(self, directory):
        for file in directory.glob('*-pid'):
            with self.assertRaises(ProcessLookupError): os.kill(int(file.read_text()), 0)

    def test_capture_requires_explicit_flag_before_launch(self):
        for mode in ('run', 'diagnose'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temporary:
                directory = Path(temporary); source, tap = self.fixtures(directory)
                result = self.invoke(directory, source, tap, allow=False, mode=mode)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertFalse((directory / 'source-pid').exists())
                self.assertFalse((directory / 'report.json').exists())

    def test_complete_pipe_and_supervisor_flow_measures_known_added_delay(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary); source, tap = self.fixtures(directory)
            result = self.invoke(directory, source, tap)
            report = json.loads((directory / 'report.json').read_text())
            self.assertEqual(result.returncode, 0, (report.get('error'), result.stderr, result.stdout))
            self.assertEqual(report['status'], 'measured_owned_source')
            self.assertEqual(report['comparison']['valid_pairs'], 20)
            for value in report['comparison']['added_delay_ms'].values(): self.assertAlmostEqual(value, 100, places=5)
            for pair in report['comparison']['pairs']:
                self.assertAlmostEqual(pair['direct_delay_ms'], 70, places=5)
                self.assertAlmostEqual(pair['processed_delay_ms'], 170, places=5)
            self.assertFalse(report['mvp_latency_qualified'])
            self.assertFalse(report['recorded_audio_on_disk'])
            self.assertNotIn('input_blocks', report['phases']['direct'])
            stimulus, _ = runner.stimulus(48000)
            energy = float(np.dot(stimulus.astype(np.float64), stimulus.astype(np.float64)))
            for phase in ('direct', 'processed'):
                levels = report['phases'][phase]['input_levels']
                frames = report['phases'][phase]['capture_frames']
                self.assertEqual(levels['sample_count'], frames)
                self.assertAlmostEqual(levels['rms'], (energy / frames)**.5, places=12)
                self.assertAlmostEqual(levels['peak_abs'], .01, places=8)
                self.assertEqual(levels['nonzero_samples'], int(np.count_nonzero(stimulus)))
                self.assertEqual(levels['near_full_scale_samples'], 0)
                self.assertTrue(all(isinstance(value, (int, float)) for value in levels.values()))
                diagnostics = report['phases'][phase]['signal_diagnostics']
                self.assertEqual(diagnostics['background']['levels']['nonzero_samples'], 0)
                self.assertEqual(len(diagnostics['markers']), 20)
                self.assertTrue(all(row['correct_minus_control_ncc'] > .6 for row in diagnostics['markers']))
                self.assertTrue(all(row['bandpass']['correct']['status'] == 'ok' for row in diagnostics['markers']))
                self.assertFalse(diagnostics['bandpass']['timing_qualified'])
            self.assert_children_reaped(directory)

    def test_filtered_diagnostic_cannot_override_failed_raw_measurement(self):
        for mode in ('diagnose', 'run'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temporary:
                directory = Path(temporary); source, tap = self.fixtures(directory, 'low_frequency_noise')
                result = self.invoke(directory, source, tap, mode=mode)
                report = json.loads((directory / 'report.json').read_text())
                direct = report['phases']['direct']
                self.assertTrue(all(row['status'] == 'low_correlation' for row in direct['markers']))
                self.assertTrue(all(row['bandpass']['correct']['status'] == 'ok'
                                    for row in direct['signal_diagnostics']['markers']))
                self.assertFalse((directory / 'tap-pid').exists())
                self.assertFalse(report['physical_latency_verified'])
                self.assertFalse(report['mvp_latency_qualified'])
                if mode == 'diagnose':
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertNotIn('comparison', report)
                else:
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertEqual(report['status'], 'invalid_markers')
                    self.assertEqual(report['comparison']['valid_pairs'], 0)
                    self.assertIsNone(report['comparison']['added_delay_ms'])
                self.assert_children_reaped(directory)

    def test_short_diagnosis_never_launches_tap_or_claims_paired_latency(self):
        for behavior in ('valid', 'silent'):
            with self.subTest(behavior=behavior), tempfile.TemporaryDirectory() as temporary:
                directory = Path(temporary); source, tap = self.fixtures(directory, behavior)
                tap.unlink()
                result = self.invoke(directory, source, tap, mode='diagnose')
                report = json.loads((directory / 'report.json').read_text())
                self.assertEqual(result.returncode, 0, (report, result.stderr))
                self.assertEqual(report['status'], 'diagnostic_capture_complete')
                self.assertEqual(set(report['phases']), {'direct'})
                self.assertEqual(len(report['markers']), 3)
                self.assertNotIn('comparison', report)
                self.assertFalse(report['physical_latency_verified'])
                self.assertFalse(report['mvp_latency_qualified'])
                self.assertFalse((directory / 'tap-pid').exists())
                direct = report['phases']['direct']
                self.assertLess(direct['capture_frames'] / 48000, 6)
                if behavior == 'silent':
                    self.assertTrue(all(row['status'] == 'missing_signal' for row in direct['markers']))
                    self.assertTrue(all(row['correct_minus_control_ncc'] is None
                                        for row in direct['signal_diagnostics']['markers']))
                self.assert_children_reaped(directory)

    def test_diagnostic_truncation_is_capture_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary); source, tap = self.fixtures(directory, 'truncated')
            result = self.invoke(directory, source, tap, mode='diagnose')
            report = json.loads((directory / 'report.json').read_text())
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertEqual(report['status'], 'failed')
            self.assertFalse((directory / 'tap-pid').exists())
            self.assert_children_reaped(directory)

    def test_truncated_pipe_is_failure_not_partial_measurement(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary); source, tap = self.fixtures(directory, 'truncated')
            result = self.invoke(directory, source, tap)
            self.assertEqual(result.returncode, 1, result.stderr + result.stdout)
            report = json.loads((directory / 'report.json').read_text())
            self.assertEqual(report['status'], 'failed')
            self.assertIn('Truncated capture', report['error'])
            self.assertNotIn('comparison', report)
            self.assert_children_reaped(directory)

    def test_error_event_reaps_still_running_capture(self):
        for behavior in ('fail', 'fail_processed'):
            with self.subTest(behavior=behavior), tempfile.TemporaryDirectory() as temporary:
                directory = Path(temporary); source, tap = self.fixtures(directory, behavior)
                result = self.invoke(directory, source, tap)
                self.assertEqual(result.returncode, 1, result.stderr + result.stdout)
                report = json.loads((directory / 'report.json').read_text())
                self.assertIn('injected capture failure', report['error'])
                self.assert_children_reaped(directory)

    def test_binary_reader_rejects_bad_payloads(self):
        header = {'schema':1, 'sample_count':10, 'capture_channels':1}
        prefix = json.dumps(header).encode() + b'\n'
        good = np.zeros(10, dtype='<f4').tobytes()
        for payload in (good[:-1], good + b'x', np.full(10, np.nan, dtype='<f4').tobytes()):
            with self.assertRaises(ValueError): runner.read_payload(io.BytesIO(prefix + payload))
        for count in (0, 45 * 48000 + 1, 10.0, True):
            bad = json.dumps({**header, 'sample_count':count}).encode() + b'\n'
            with self.assertRaises(ValueError): runner.read_payload(io.BytesIO(bad))

    def test_supervisor_owns_graceful_child_termination(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            child_script = directory / 'child.py'
            child_script.write_text(textwrap.dedent('''
                import os, signal, time
                def stop(*_):
                    signal.signal(signal.SIGTERM, lambda *_: os._exit(2))
                    time.sleep(.2)
                    os._exit(0)
                signal.signal(signal.SIGTERM, stop)
                print('ready', flush=True)
                while True: time.sleep(.01)
            '''))
            supervisor_script = directory / 'supervisor.py'
            supervisor_script.write_text(textwrap.dedent('''
                import signal, subprocess, sys, time
                stopped = False
                def stop(*_):
                    global stopped
                    stopped = True
                signal.signal(signal.SIGTERM, stop)
                child = subprocess.Popen([sys.executable, sys.argv[1]], stdout=subprocess.PIPE)
                assert child.stdout.readline() == b'ready\\n'
                print(child.pid, flush=True)
                while not stopped: time.sleep(.01)
                child.terminate()
                sys.exit(child.wait(timeout=2))
            '''))
            process = subprocess.Popen([sys.executable, str(supervisor_script), str(child_script)],
                                       stdout=subprocess.PIPE, start_new_session=True)
            try:
                child_pid = int(process.stdout.readline())
                runner.stop(process)
                self.assertEqual(process.returncode, 0, 'Child must receive one graceful shutdown request from its supervisor')
                with self.assertRaises(ProcessLookupError): os.kill(child_pid, 0)
            finally:
                runner.stop(process)
                process.stdout.close()

    def test_stimulus_contains_twenty_separated_bounded_markers(self):
        for rate in (44100, 48000):
            pcm, markers = runner.stimulus(rate)
            self.assertEqual(len(markers), 20)
            self.assertEqual(len(set(m['marker_id'] for m in markers)), 20)
            self.assertLessEqual(np.max(np.abs(pcm)), .010001)
            self.assertLess(len(pcm) / rate, 40)
            for left, right in zip(markers, markers[1:]):
                self.assertEqual(right['frame'] - left['frame'], round(1.5 * rate))


if __name__ == '__main__':
    unittest.main()
