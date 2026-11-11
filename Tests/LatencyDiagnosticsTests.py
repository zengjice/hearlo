"""Offline controls for scalar diagnostics; no audio-device access."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Tools'))
import latency_diagnostics as diagnostics
import latency_measurement as meter


class LatencyDiagnosticsTests(unittest.TestCase):
    def timeline(self, rate=48000, drift=0, origin=2**60):
        count, quantum = rate * 3, rate // 100
        blocks = [[i, quantum, i, origin + round(i * 1e9 / rate * (1 + drift / 1e6))]
                  for i in range(0, count, quantum)]
        return meter.BlockTimeline(blocks, count, rate, (1, 1))

    def fixture(self, rate=48000, emitted_id=5, noise=False):
        capture = self.timeline(rate, 150)
        source = self.timeline(rate, -100, 2**60 + 53_000_000)
        samples = np.random.default_rng(48).normal(0, .0001, capture.frames) if noise else np.zeros(capture.frames)
        arrival = round(capture.frame_at_ns(source.time_ns(rate) + 70_000_000))
        if emitted_id is not None:
            reference = meter.marker(emitted_id, rate)
            samples[arrival:arrival + len(reference)] += reference
        measured = meter.measure_recording(samples, [{'marker_id': 5, 'frame': rate}], capture, source, 0)
        return samples, measured, capture

    def test_known_tone_band_powers_and_dc_rejection(self):
        for rate in (44100, 48000):
            t = np.arange(rate) / rate
            for band, frequency in enumerate((100, 600, 2000, 6000)):
                samples = .1 + .02 * np.sin(2 * np.pi * frequency * t)
                result = diagnostics.window_levels(samples, rate, 0, rate)
                self.assertAlmostEqual(result['ac_rms'], .02 / 2**.5, places=10)
                self.assertAlmostEqual(result['band_rms'][band], .02 / 2**.5, places=7)
                self.assertLess(sum(v**2 for i, v in enumerate(result['band_rms']) if i != band), 1e-12)

    def test_spectral_sum_and_maximum_window_match_time_domain(self):
        rng = np.random.default_rng(17)
        for count in (3102, 3103):
            samples = rng.normal(0, .01, count) + .2
            result = diagnostics.window_levels(samples, 48000, 0, count)
            ac, taper = samples - samples.mean(), np.hanning(count)
            expected = np.sum((ac * taper)**2) / np.sum(taper**2)
            self.assertAlmostEqual(sum(v**2 for v in result['band_rms']), expected, places=13)
            maximum = max(np.std(samples[i:i + 3072]) for i in range(count - 3072 + 1))
            self.assertAlmostEqual(result['max_marker_window_ac_rms'], maximum, places=12)

    def test_windows_follow_hardware_clock_and_keep_input_unchanged(self):
        for rate in (44100, 48000):
            samples, measured, capture = self.fixture(rate)
            original = samples.copy()
            report = diagnostics.recording_diagnostics(samples, measured, capture)
            source_ns = measured[0]['source_host_ns']
            background = report['background']
            expected_first = capture.frame_at_ns(source_ns - 750_000_000)
            self.assertLess(abs(background['first_frame'] - expected_first), 1)
            self.assertEqual(background['levels']['nonzero_samples'], 0)
            row = report['markers'][0]
            self.assertEqual(row['correct_marker_status'], 'ok')
            self.assertGreater(row['correct_minus_control_ncc'], .6)
            self.assertEqual(row['bandpass']['correct']['status'], 'ok')
            self.assertGreater(row['bandpass']['correct_minus_control_ncc'], .6)
            self.assertFalse(report['bandpass']['timing_qualified'])
            self.assertGreater(row['arrival_window']['max_marker_window_ac_rms'], .001)
            self.assertIsNone(row['window_to_background_ac_rms_ratio'])
            np.testing.assert_array_equal(samples, original)
            json.dumps(report, allow_nan=False)

    def test_gain_scales_levels_but_not_ratio_or_match_advantage(self):
        samples, measured, capture = self.fixture(noise=True)
        base = diagnostics.recording_diagnostics(samples, measured, capture)
        doubled, _, _ = self.fixture(noise=True)
        doubled *= 2
        source = self.timeline(48000, -100, 2**60 + 53_000_000)
        measured2 = meter.measure_recording(doubled, [{'marker_id': 5, 'frame': 48000}], capture, source, 0)
        scaled = diagnostics.recording_diagnostics(doubled, measured2, capture)
        for a, b in [(base['background'], scaled['background']),
                     (base['markers'][0]['arrival_window'], scaled['markers'][0]['arrival_window'])]:
            self.assertAlmostEqual(2 * a['ac_rms'], b['ac_rms'], places=12)
            np.testing.assert_allclose(np.array(a['band_rms']) * 2, b['band_rms'], rtol=1e-10)
        for key in ('window_to_background_ac_rms_ratio', 'correct_minus_control_ncc'):
            self.assertAlmostEqual(base['markers'][0][key], scaled['markers'][0][key], places=10)

    def test_wrong_id_does_not_become_an_accepted_delay(self):
        samples, measured, capture = self.fixture(emitted_id=5 ^ 32768)
        original = json.dumps(measured)
        row = diagnostics.recording_diagnostics(samples, measured, capture)['markers'][0]
        self.assertEqual(row['correct_marker_status'], 'low_correlation')
        self.assertEqual(row['control_marker_status'], 'ok')
        self.assertLess(row['correct_minus_control_ncc'], -.6)
        self.assertEqual(row['bandpass']['correct']['status'], 'low_correlation')
        self.assertEqual(row['bandpass']['control']['status'], 'ok')
        self.assertLess(row['bandpass']['correct_minus_control_ncc'], -.6)
        self.assertNotIn('delay_ms', measured[0])
        self.assertEqual(json.dumps(measured), original)

    def test_silence_and_noise_do_not_get_diagnostic_latency(self):
        for noise in (False, True):
            samples, measured, capture = self.fixture(emitted_id=None, noise=noise)
            report = diagnostics.recording_diagnostics(samples, measured, capture)
            row = report['markers'][0]
            self.assertIn(row['correct_marker_status'], ('missing_signal', 'low_correlation'))
            self.assertNotIn('delay_ms', row)
            self.assertNotIn('sample_index', row)
            self.assertTrue(report['diagnostic_only'])
            for arm in ('correct', 'control'):
                self.assertEqual(set(row['bandpass'][arm]),
                                 {'status', 'normalized_correlation', 'peak_ratio', 'polarity'})
                self.assertIn(row['bandpass'][arm]['status'], ('missing_signal', 'low_correlation'))
            if not noise:
                self.assertIsNone(row['correct_minus_control_ncc'])
                self.assertIsNone(row['window_to_background_ac_rms_ratio'])
            json.dumps(report, allow_nan=False)

    def test_missing_background_or_arrival_is_not_clamped(self):
        capture = self.timeline()
        for position, missing in [(9600, 'background'), (110400, 'arrival')]:
            samples = np.zeros(capture.frames)
            measured = meter.measure_recording(samples, [{'marker_id': 5, 'frame': position}], capture, capture, 0)
            report = diagnostics.recording_diagnostics(samples, measured, capture)
            window = report['background'] if missing == 'background' else report['markers'][0]['arrival_window']
            self.assertEqual(window['status'], 'unavailable_window')
            self.assertNotIn('levels', window)
            self.assertIsNone(report['markers'][0]['window_to_background_ac_rms_ratio'])

    def test_bandpass_preserves_raw_clipping_rejection(self):
        samples, _, capture = self.fixture()
        samples = np.clip(samples * 150, -1, 1)
        source = self.timeline(48000, -100, 2**60 + 53_000_000)
        measured = meter.measure_recording(samples, [{'marker_id': 5, 'frame': 48000}], capture, source, 0)
        report = diagnostics.recording_diagnostics(samples, measured, capture)
        self.assertEqual(report['markers'][0]['bandpass']['correct']['status'], 'clipped_signal')

    def test_bandpass_does_not_pad_missing_filter_context(self):
        capture = self.timeline()
        for position in (2640, 110400):
            samples = np.zeros(capture.frames)
            measured = meter.measure_recording(samples, [{'marker_id': 5, 'frame': position}], capture, capture, 0)
            row = diagnostics.recording_diagnostics(samples, measured, capture)['markers'][0]
            self.assertEqual(row['bandpass']['correct']['status'], 'truncated_search')
            self.assertIsNone(row['bandpass']['correct']['normalized_correlation'])

    def test_invalid_recording_is_rejected(self):
        samples, measured, capture = self.fixture()
        for bad in (samples[:-1], np.full(len(samples), np.nan), samples.reshape(-1, 2)):
            with self.assertRaises(ValueError): diagnostics.recording_diagnostics(bad, measured, capture)
        with self.assertRaises(ValueError): diagnostics.recording_diagnostics(samples, [], capture)


if __name__ == '__main__':
    unittest.main()
