#!/usr/bin/env python3
"""Exercise supervisor decisions with owned synthetic children, without audio devices."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest


class WatchdogTests(unittest.TestCase):
    def run_script(self, body, options=(), app=False, control_input=None):
        with tempfile.TemporaryDirectory() as directory:
            probe = Path(directory) / "probe"
            probe.write_text(
                f"#!{sys.executable}\n"
                "import json,time\n"
                "def emit(value): print(json.dumps(value),flush=True)\n" + body)
            probe.chmod(0o700)
            target = Path(directory) / "会議 Target.app"
            target.mkdir()
            selection = ["--app", str(target)] if app else ["--source-pid", "123"]
            result = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / "Tools/probe_watchdog.py"),
                                     "--probe", str(probe), *selection, "--stall-ms", "250", *options],
                                    input=control_input, capture_output=True, text=True, timeout=5)
            return result, [json.loads(line) for line in result.stdout.splitlines()]

    def run_probe(self, frame_expression):
        return self.run_script(
            "emit({'event':'started'})\n"
            "for index in range(30):\n"
            f" emit({{'event':'progress','frames':{frame_expression},'layout_errors':0,'nonzero_input_frames':0}})\n"
            " time.sleep(.04)\n")

    @staticmethod
    def old_route():
        return ("emit({'event':'started','stream_epoch':1})\n"
                "emit({'event':'progress','stream_epoch':1,'frames':100000,'layout_errors':0})\n"
                "time.sleep(.05)\n"
                "emit({'event':'finished','stream_epoch':1})\n")

    @staticmethod
    def rebuild():
        return "emit({'event':'route_rebuild','previous_stream_epoch':1,'next_stream_epoch':2,'old_route_released':True})\n"

    def test_silent_audio_is_healthy_if_callbacks_advance(self):
        result, events = self.run_probe("(index+1)*160")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(events[-1]["event"], "watchdog_finished")
        self.assertFalse(any(e["event"] == "watchdog_bypass" for e in events))

    def test_app_waiting_state_preserves_selection_and_callback_progress(self):
        result, events = self.run_script(
            "import sys\nfrom pathlib import Path\n"
            "assert '--pid' not in sys.argv\n"
            "assert Path(sys.argv[sys.argv.index('--app')+1]).name == '会議 Target.app'\n"
            "emit({'event':'app_sources_changed','stream_epoch':1,'processes':[],'waiting_for_source':True})\n"
            "emit({'event':'started','stream_epoch':1})\n"
            "for index in range(20):\n"
            " emit({'event':'progress','stream_epoch':1,'frames':(index+1)*160,'layout_errors':0,'nonzero_input_frames':0})\n"
            " time.sleep(.04)\n", app=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(events[0]['event'], 'app_sources_changed')
        self.assertTrue(events[0]['waiting_for_source'])
        self.assertEqual(events[-1]['event'], 'watchdog_finished')

    def test_app_membership_churn_does_not_renew_callback_deadline(self):
        result, events = self.run_script(
            "emit({'event':'started','stream_epoch':1})\n"
            "emit({'event':'progress','stream_epoch':1,'frames':160,'layout_errors':0})\n"
            "for index in range(30):\n"
            " emit({'event':'app_sources_changed','stream_epoch':1,'processes':[],'waiting_for_source':True})\n"
            " time.sleep(.04)\n", app=True)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(events[-1]['reason'], 'callback_progress_timeout')
        self.assertEqual(events[-1]['last_callback_frames'], 160)
        self.assertLess(events[-1]['last_progress_age_ms'], 750)

    def test_stale_app_membership_after_rebuild_is_rejected(self):
        result, events = self.run_script(self.old_route() + self.rebuild() +
            "emit({'event':'app_sources_changed','stream_epoch':1,'processes':[]})\ntime.sleep(2)\n",
            ['--rebuilds', '1'], app=True)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn('unexpected stream epoch', events[-1]['message'])

    def test_app_membership_after_finished_is_rejected(self):
        result, events = self.run_script(self.old_route() +
            "emit({'event':'app_sources_changed','stream_epoch':1,'processes':[]})\ntime.sleep(2)\n", app=True)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn('changed app sources in an invalid phase', events[-1]['message'])

    def test_app_and_pid_selectors_are_mutually_exclusive(self):
        result, events = self.run_script("raise RuntimeError('Must not launch')\n", ['--source-pid', '123'], app=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn('not allowed with argument', result.stderr)
        self.assertEqual(events, [])

    def test_duration_supports_native_eight_hour_limit(self):
        for seconds in [1, 300, 301, 3600, 28800]:
            with self.subTest(seconds=seconds):
                result, events = self.run_script(
                    "import sys\n"
                    f"assert float(sys.argv[sys.argv.index('--seconds')+1]) == {seconds}\n"
                    "emit({'event':'started'})\n"
                    "emit({'event':'progress','frames':160,'layout_errors':0})\n"
                    "time.sleep(.05)\n", ['--seconds', str(seconds)], app=seconds > 300)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(events[-1]['event'], 'watchdog_finished')

    def test_invalid_duration_is_rejected_before_launch(self):
        for seconds in ['0', '0.999', '28800.1', 'inf', 'nan']:
            with self.subTest(seconds=seconds):
                result, events = self.run_script("raise RuntimeError('Must not launch')\n",
                                                 ['--seconds', seconds])
                self.assertEqual(result.returncode, 2)
                self.assertIn('Invalid PID, duration or watchdog deadline', result.stderr)
                self.assertEqual(events, [])

    def test_explicit_acoustic_configuration_reaches_only_the_owned_probe(self):
        result, events = self.run_script(
            "import sys\n"
            "assert float(sys.argv[sys.argv.index('--acoustic-threshold')+1]) == .8\n"
            "emit({'event':'started'})\n"
            "emit({'event':'progress','frames':160,'layout_errors':0})\n"
            "time.sleep(.05)\n", ['--acoustic-threshold', '.8'])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(events[-1]['event'], 'watchdog_finished')

    def test_invalid_acoustic_threshold_is_rejected_before_launch(self):
        for threshold in ['0', '-0.1', '1.001', 'inf', 'nan']:
            with self.subTest(threshold=threshold):
                result, events = self.run_script("raise RuntimeError('Must not launch')\n",
                                                ['--acoustic-threshold', threshold])
                self.assertEqual(result.returncode, 2)
                self.assertIn('Experimental acoustic threshold', result.stderr)
                self.assertEqual(events, [])

    def test_processing_controls_reach_owned_child_and_controller_eof_is_preserved(self):
        result, events = self.run_script(
            "import sys\n"
            "assert sys.argv[sys.argv.index('--control-stdin')+1] == '1'\n"
            "emit({'event':'started','stream_epoch':1})\n"
            "assert sys.stdin.read() == 'pause\\nresume\\npause\\n'\n"
            "emit({'event':'processing_requested','stream_epoch':1,'enabled':False,'control_revision':4,'controller_disconnected':True})\n"
            "emit({'event':'progress','stream_epoch':1,'frames':160,'layout_errors':0})\n"
            "time.sleep(.05)\n", ['--acoustic-threshold', '.8', '--control-stdin'],
            control_input='pause\nresume\npause\n')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(any(e['event'] == 'processing_requested' and e['controller_disconnected'] for e in events))
        self.assertEqual(events[-1]['event'], 'watchdog_finished')

    def test_processing_acknowledgments_do_not_extend_callback_deadline(self):
        result, events = self.run_script(
            "emit({'event':'started','stream_epoch':1})\n"
            "emit({'event':'progress','stream_epoch':1,'frames':160,'layout_errors':0})\n"
            "for index in range(30):\n"
            " emit({'event':'processing_requested','stream_epoch':1,'enabled':False,'control_revision':index+2})\n"
            " time.sleep(.04)\n", ['--acoustic-threshold', '.8', '--control-stdin'], control_input='')
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(events[-1]['reason'], 'callback_progress_timeout')
        self.assertLess(events[-1]['last_progress_age_ms'], 750)

    def test_processing_control_requires_explicit_detector(self):
        result, events = self.run_script("raise RuntimeError('Must not launch')\n", ['--control-stdin'])
        self.assertEqual(result.returncode, 2)
        self.assertIn('requires an explicit experimental acoustic detector', result.stderr)
        self.assertEqual(events, [])

    def test_processing_acknowledgment_with_wrong_epoch_is_rejected(self):
        result, events = self.run_script(
            "emit({'event':'started','stream_epoch':1})\n"
            "emit({'event':'processing_requested','stream_epoch':2})\n"
            "time.sleep(2)\n", ['--acoustic-threshold', '.8', '--control-stdin'], control_input='')
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn('unexpected stream epoch', events[-1]['message'])

    def test_long_duration_does_not_relax_callback_deadline(self):
        result, events = self.run_script(
            "emit({'event':'started'})\n"
            "emit({'event':'progress','frames':160,'layout_errors':0})\n"
            "time.sleep(2)\n", ['--seconds', '28800'])
        self.assertEqual(result.returncode, 2)
        self.assertEqual(events[-1]['reason'], 'callback_progress_timeout')
        self.assertLess(events[-1]['last_progress_age_ms'], 750)

    def test_heartbeat_without_callback_progress_is_not_healthy(self):
        result, events = self.run_probe("160")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(events[-1]["reason"], "callback_progress_timeout")
        self.assertLess(events[-1]["last_progress_age_ms"], 750)

    def test_started_probe_that_never_runs_a_callback_times_out(self):
        result, events = self.run_probe("0")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(events[-1]["reason"], "startup_timeout")
        self.assertLess(events[-1]["last_progress_age_ms"], 750)

    def test_activation_hang_is_guarded_before_started_ack(self):
        result, events = self.run_script("emit({'event':'route_prepared'})\ntime.sleep(2)\n")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(events[-1]["reason"], "startup_timeout")
        self.assertLess(events[-1]["last_progress_age_ms"], 750)

    def test_new_epoch_can_restart_its_callback_counter(self):
        result, events = self.run_script(self.old_route() + self.rebuild() +
            "emit({'event':'route_prepared','stream_epoch':2})\n"
            "emit({'event':'started','stream_epoch':2})\n"
            "for index in range(20):\n"
            " emit({'event':'progress','stream_epoch':2,'frames':(index+1)*160,'layout_errors':0})\n"
            " time.sleep(.04)\n", ["--rebuilds", "1"])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(events[-1]["event"], "watchdog_finished")
        self.assertEqual(events[-1]["stream_epoch"], 2)
        self.assertEqual([e["stream_epoch"] for e in events if e["event"] == "watchdog_started"], [1, 2])

    def test_repeated_started_messages_do_not_renew_the_deadline(self):
        result, events = self.run_script(
            "for index in range(30):\n"
            " emit({'event':'started'})\n"
            " emit({'event':'progress','frames':160,'layout_errors':0})\n"
            " time.sleep(.04)\n")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(events[-1]["reason"], "callback_progress_timeout")
        self.assertLess(events[-1]["last_progress_age_ms"], 750)

    def test_repeated_prepared_messages_do_not_renew_the_deadline(self):
        result, events = self.run_script(
            "for index in range(30):\n"
            " emit({'event':'route_prepared'})\n"
            " time.sleep(.04)\n")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(events[-1]["reason"], "startup_timeout")
        self.assertLess(events[-1]["last_progress_age_ms"], 750)

    def test_lifecycle_churn_is_not_callback_progress(self):
        result, events = self.run_script(
            "emit({'event':'started','stream_epoch':1})\n"
            "emit({'event':'progress','stream_epoch':1,'frames':160,'layout_errors':0})\n"
            "for epoch in range(1,10):\n"
            " emit({'event':'finished','stream_epoch':epoch})\n"
            " emit({'event':'route_rebuild','previous_stream_epoch':epoch,'next_stream_epoch':epoch+1,'old_route_released':True})\n"
            " emit({'event':'route_prepared','stream_epoch':epoch+1})\n"
            " emit({'event':'started','stream_epoch':epoch+1})\n"
            " time.sleep(.06)\n", ["--rebuilds", "10"])
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(events[-1]["reason"], "callback_progress_timeout")
        self.assertLess(events[-1]["last_progress_age_ms"], 750)

    def test_teardown_hang_is_still_guarded(self):
        result, events = self.run_script(self.old_route() + "time.sleep(2)\n")
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(events[-1]["phase"], "stopping")
        self.assertEqual(events[-1]["reason"], "callback_progress_timeout")

    def test_recreation_hang_is_still_guarded(self):
        result, events = self.run_script(self.old_route() + self.rebuild() + "time.sleep(2)\n", ["--rebuilds", "1"])
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(events[-1]["stream_epoch"], 2)
        self.assertEqual(events[-1]["phase"], "preparing")
        self.assertEqual(events[-1]["reason"], "callback_progress_timeout")

    def test_reactivation_hang_is_still_guarded(self):
        result, events = self.run_script(self.old_route() + self.rebuild() +
            "emit({'event':'route_prepared','stream_epoch':2})\ntime.sleep(2)\n", ["--rebuilds", "1"])
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(events[-1]["phase"], "activating")
        self.assertEqual(events[-1]["reason"], "callback_progress_timeout")

    def test_old_epoch_cannot_supply_progress_after_recreation(self):
        result, events = self.run_script(self.old_route() + self.rebuild() +
            "emit({'event':'started','stream_epoch':2})\n"
            "emit({'event':'progress','stream_epoch':1,'frames':200000,'layout_errors':0})\n"
            "time.sleep(2)\n", ["--rebuilds", "1"])
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("unexpected stream epoch", events[-1]["message"])

    def test_rebuild_limit_is_enforced_by_the_supervisor(self):
        result, events = self.run_script(self.old_route() + self.rebuild() + "time.sleep(2)\n")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("invalid or excess route rebuild", events[-1]["message"])

    def test_counter_reset_without_new_epoch_is_rejected(self):
        result, events = self.run_script(
            "emit({'event':'started'})\n"
            "emit({'event':'progress','frames':100000,'layout_errors':0})\n"
            "emit({'event':'progress','frames':160,'layout_errors':0})\n"
            "time.sleep(2)\n")
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("timeline moved backwards", events[-1]["message"])

    def check_unavailable_output(self, close_reader):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            pid_file = directory / "probe.pid"
            probe = directory / "probe"
            probe.write_text(
                f"#!{sys.executable}\n"
                "import json,os,time\nfrom pathlib import Path\n"
                f"Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
                "print(json.dumps({'event':'started'}),flush=True)\n"
                "for index in range(400):\n"
                " print(json.dumps({'event':'progress','frames':160,'layout_errors':0,"
                "'diagnostic':'x'*2048}),flush=True)\n"
                "time.sleep(10)\n")
            probe.chmod(0o700)
            supervisor = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve().parents[1] / "Tools/probe_watchdog.py"),
                 "--probe", str(probe), "--source-pid", "123", "--stall-ms", "250"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
            try:
                if close_reader:
                    supervisor.stdout.close()
                    supervisor.stdout = None
                # Do not drain stdout until the supervisor has terminated and reaped its child.
                self.assertEqual(supervisor.wait(timeout=2), 1)
                self.assertTrue(pid_file.exists())
                with self.assertRaises(ProcessLookupError):
                    os.kill(int(pid_file.read_text()), 0)
            finally:
                try:
                    os.killpg(supervisor.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                supervisor.communicate(timeout=2)

    def test_stalled_diagnostics_reader_cannot_hold_probe_alive(self):
        self.check_unavailable_output(close_reader=False)

    def test_closed_diagnostics_reader_reaps_probe(self):
        self.check_unavailable_output(close_reader=True)


if __name__ == "__main__":
    unittest.main()
