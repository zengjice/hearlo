#!/usr/bin/env python3
"""Verify HAL smoke acceptance and CLI wiring using owned children, without audio."""
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'Tools/test-hal-loopback.py'
spec = importlib.util.spec_from_file_location('hal_smoke', SCRIPT)
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


def complete_report(rate=48000):
    quantum = 512 if rate == 48000 else 441
    frames = 94 * quantum
    final = {'event': 'finished', 'mode': 'bridge', 'callbacks': 94, 'frames': frames,
             'nonzero_input_frames': frames - 100, 'nonzero_output_frames': frames - 4800,
             'layout_errors': 0, 'format_changed': False,
             'playback': {'fault': 0, 'captured_frames': frames, 'played_frames': frames,
                          'normalized_frames': (frames * 48000 + rate - 1) // rate, 'generated_frames': frames}}
    source = {'event': 'finished', 'mode': 'tone', 'callbacks': 94, 'frames': 94 * 512,
              'nonzero_output_frames': 94 * 512, 'layout_errors': 0, 'format_changed': False}
    return {'bridge_started': {'event': 'started', 'mode': 'bridge', 'device_sample_rate': rate,
              'dsp_sample_rate': 48000, 'delay_frames': 4800, 'callback_frames': quantum,
              'worker_realtime_scheduling': True, 'queue_prefill_ms': 1000 * quantum / rate,
              'conversion_group_delay_ms': 0 if rate == 48000 else 1000 * 96 / rate + 2},
            'bridge': {'exit_code': 0, 'events': [final]},
            'source': {'exit_code': 0, 'events': [source]}}


class HALSmokeTests(unittest.TestCase):
    def test_valid_frame_accounting_at_both_rates(self):
        for rate in [44100, 48000]:
            with self.subTest(rate=rate):
                self.assertGreater(smoke.verify_forwarding(complete_report(rate)), 100)

    def test_input_only_is_not_success(self):
        report = complete_report()
        report['bridge']['events'][0]['nonzero_output_frames'] = 0
        with self.assertRaisesRegex(RuntimeError, 'nonzero output'):
            smoke.verify_forwarding(report)

    def test_source_must_really_emit_samples(self):
        report = complete_report()
        report['source']['events'][0]['nonzero_output_frames'] = 0
        with self.assertRaises(RuntimeError): smoke.verify_forwarding(report)

    def test_faults_and_inconsistent_accounting_are_rejected(self):
        for key, value in [('fault', 3), ('captured_frames', 0), ('played_frames', 0),
                           ('normalized_frames', 0), ('generated_frames', 0), ('generated_frames', 100000)]:
            with self.subTest(key=key, value=value):
                report = complete_report(); report['bridge']['events'][0]['playback'][key] = value
                with self.assertRaises(RuntimeError): smoke.verify_forwarding(report)

    def test_errors_empty_missing_and_duplicate_finish_are_rejected(self):
        for name in ['source', 'bridge']:
            for defect in ['exit', 'error', 'empty', 'duplicate', 'format', 'layout', 'wrong_mode', 'zero_input', 'missing_playback']:
                with self.subTest(name=name, defect=defect):
                    report = complete_report(); process = report[name]; final = process['events'][0]
                    if defect == 'exit': process['exit_code'] = 1
                    elif defect == 'error': process['events'].append({'event': 'error'})
                    elif defect == 'empty': process['events'] = []
                    elif defect == 'duplicate': process['events'].append(copy.deepcopy(final))
                    elif defect == 'format': final['format_changed'] = True
                    elif defect == 'layout': final['layout_errors'] = 1
                    elif defect == 'wrong_mode': final['mode'] = 'tap'
                    elif defect == 'zero_input':
                        if name == 'source': continue
                        final['nonzero_input_frames'] = 0
                    elif defect == 'missing_playback':
                        if name == 'source': continue
                        del final['playback']
                    with self.assertRaises(RuntimeError): smoke.verify_forwarding(report)

    def test_missing_output_evidence_is_rejected(self):
        report = complete_report(); del report['bridge']['events'][0]['nonzero_output_frames']
        with self.assertRaises(RuntimeError): smoke.verify_forwarding(report)

    def test_timing_and_callback_contract_is_enforced(self):
        for key, value in [('device_sample_rate', 32000), ('dsp_sample_rate', 44100), ('delay_frames', 9600),
                           ('callback_frames', 2048), ('queue_prefill_ms', 50), ('worker_realtime_scheduling', False)]:
            with self.subTest(key=key):
                report = complete_report(); report['bridge_started'][key] = value
                with self.assertRaises(RuntimeError): smoke.verify_forwarding(report)

    def run_cli(self, output_frames):
        fixture = complete_report()
        fixture['bridge']['events'][0]['nonzero_output_frames'] = output_frames
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); probe = root / 'probe'; report = root / 'report.json'
            probe.write_text(f'#!{sys.executable}\n' +
                'import json,signal,sys,time\n' + f'fixture={fixture!r}\n' +
                'def emit(value): print(json.dumps(value),flush=True)\n'
                'if sys.argv[1]=="tone":\n'
                ' assert sys.argv[sys.argv.index("--output")+1]=="com.gravtice.hearlo.audio.speaker"\n'
                ' emit({"event":"started","mode":"tone"})\n'
                ' emit(fixture["source"]["events"][0])\n'
                'else:\n'
                ' assert sys.argv[sys.argv.index("--output")+1]=="test-physical-output"\n'
                ' stop=False\n'
                ' def finish(*args):\n'
                '  global stop\n'
                '  stop=True\n'
                ' signal.signal(signal.SIGTERM,finish)\n'
                ' emit(fixture["bridge_started"])\n'
                ' while not stop: time.sleep(.01)\n'
                ' emit(fixture["bridge"]["events"][0])\n')
            probe.chmod(0o700)
            result = subprocess.run([sys.executable, str(SCRIPT), '--probe', str(probe), '--seconds', '1',
                                     '--output', 'test-physical-output', '--report', str(report)],
                                    capture_output=True, text=True, timeout=15)
            return result, json.loads(report.read_text())

    def test_cli_rejects_input_only_and_cleans_up_child(self):
        result, report = self.run_cli(0)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(report['result'], 'failed')
        self.assertFalse(report['forwarding_callbacks_verified'])
        self.assertEqual(report['bridge']['exit_code'], 0)

    def test_cli_validates_forwarding_without_claiming_acoustic_latency(self):
        result, report = self.run_cli(43328)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(report['result'], 'passed')
        self.assertTrue(report['forwarding_callbacks_verified'])
        self.assertFalse(report['acoustic_latency_verified'])
        self.assertEqual(report['output_uid'], 'test-physical-output')
        self.assertAlmostEqual(report['software_pipeline_delay_ms'], 110.66666666666667)


if __name__ == '__main__':
    unittest.main()
