"""Known-delay and invalid-signal controls without any audio-device access."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Tools'))
import latency_measurement as meter


class LatencyMeasurementTests(unittest.TestCase):
    def test_scalar_levels_distinguish_silence_dc_gain_and_clipping(self):
        silence = meter.signal_levels(np.zeros(4, dtype=np.float32))
        self.assertEqual(silence, {'sample_count': 4, 'rms': 0., 'peak_abs': 0.,
                                  'dc_mean': 0., 'nonzero_samples': 0, 'near_full_scale_samples': 0})
        samples = np.array([-.25, .25, -.25, .25], dtype=np.float32)
        original = samples.copy()
        levels = meter.signal_levels(samples)
        self.assertEqual(levels['rms'], .25)
        self.assertEqual(levels['peak_abs'], .25)
        self.assertEqual(levels['dc_mean'], 0)
        self.assertEqual(levels['nonzero_samples'], 4)
        self.assertEqual(meter.signal_levels(samples * 2)['rms'], .5)
        self.assertEqual(meter.signal_levels(samples + .125)['dc_mean'], .125)
        self.assertEqual(meter.signal_levels(np.array([-1., 0., 1.]))['near_full_scale_samples'], 2)
        np.testing.assert_array_equal(samples, original)

    def test_scalar_levels_reject_invalid_pcm(self):
        for bad in [np.array([]), np.array([np.nan]), np.array([np.inf]), np.zeros((2, 2))]:
            with self.assertRaises(ValueError): meter.signal_levels(bad)

    def timeline(self, rate=48000, drift_ppm=0, origin=2**60, frames=96000, quantum=480):
        blocks = [[i, min(quantum, frames - i), 123456.5 + i,
                   origin + round(i * 1e9 / rate * (1 + drift_ppm / 1e6))]
                  for i in range(0, frames, quantum)]
        return meter.BlockTimeline(blocks, frames, rate, (1, 1)), blocks

    def test_callback_timeline_rejects_drops_duplicates_and_clock_jumps(self):
        _, original = self.timeline()
        for field, change in [(0, 1), (2, 480), (2, -480), (3, 1_000_000), (3, -10_000_000)]:
            blocks = [row.copy() for row in original]
            blocks[5][field] += change
            with self.assertRaises(ValueError): meter.BlockTimeline(blocks, 96000, 48000, (1, 1))
        with self.assertRaises(ValueError): meter.BlockTimeline(original, 95999, 48000, (1, 1))
        with self.assertRaises(ValueError): self.timeline(drift_ppm=1500)

    def test_callback_timeline_maps_independent_drifting_clocks(self):
        source, _ = self.timeline(drift_ppm=-150, origin=2**60 + 11)
        capture, _ = self.timeline(drift_ppm=200, origin=2**60 - 80_000_000)
        source_ns = source.time_ns(12000)
        arrival_frame = round(capture.frame_at_ns(source_ns + 150_000_000))
        samples = np.zeros(capture.frames)
        signal = meter.marker(3, 48000)
        samples[arrival_frame:arrival_frame + len(signal)] = signal
        result = meter.measure_recording(samples, [{'marker_id': 3, 'frame': 12000}], capture, source, 0)[0]
        self.assertEqual(result['status'], 'ok', result)
        self.assertAlmostEqual(result['delay_ms'], 150, delta=1000 / 48000)
        self.assertAlmostEqual(capture.diagnostics['drift_ppm'], 200, places=2)
        self.assertLess(abs(capture.frame_at_ns(capture.time_ns(11111)) - 11111), .001)

    def test_callback_timeline_converts_integer_mach_ticks(self):
        origin = 2**60
        blocks = [[i, 480, i, origin + i * 500] for i in range(0, 96000, 480)]
        timeline = meter.BlockTimeline(blocks, 96000, 48000, (125, 3))
        self.assertEqual(timeline.time_ns(48000) - timeline.time_ns(0), 1_000_000_000)
        self.assertLess(timeline.frame_at_ns(timeline.origin_ns - 1), 0)
        self.assertGreater(timeline.frame_at_ns(timeline.origin_ns + 3_000_000_000), timeline.frames)

    def test_markers_have_bounded_level_and_tapered_edges(self):
        for rate in [44100, 48000]:
            for marker_id in range(20):
                signal = meter.marker(marker_id, rate)
                self.assertEqual(len(signal), round(.064 * rate))
                self.assertAlmostEqual(float(np.max(np.abs(signal))), .01, places=8)
                self.assertEqual(float(signal[0]), 0)
                self.assertEqual(float(signal[-1]), 0)
                self.assertLess(abs(float(signal.mean())), 1e-9)

    def test_known_delays_with_large_host_clock_origins(self):
        clock = 2**60 + 12345
        for rate in [44100, 48000]:
            for delay_ms in [0, 10, 100, 150, 500, 900]:
                with self.subTest(rate=rate, delay_ms=delay_ms):
                    signal = meter.marker(9, rate)
                    pcm = np.zeros(2 * rate)
                    start = round((.25 + delay_ms / 1000) * rate)
                    pcm[start:start + len(signal)] = signal
                    result = meter.measure_marker(pcm, 9, rate, clock, clock + 250_000_000)
                    self.assertEqual(result['status'], 'ok', result)
                    self.assertAlmostEqual(result['delay_ms'], delay_ms, delta=1000 / rate)

    def test_independent_reference_survives_gain_polarity_noise_and_dc(self):
        rng = np.random.default_rng(121)
        reference = rng.choice([-1., 1.], size=2048) * .01
        for gain in [.05, .5, -2., 5.]:
            pcm = rng.normal(0, abs(gain) * .0002, 12000) + .1
            pcm[1703:1703 + len(reference)] += gain * reference
            result = meter.find_marker(pcm, reference, 48000, 100, 7000)
            self.assertEqual(result['status'], 'ok', result)
            self.assertEqual(result['sample_index'], 1703)
            self.assertEqual(result['polarity'], 1 if gain > 0 else -1)

    def test_wrong_marker_is_not_a_delay_measurement(self):
        pcm = np.zeros(96000)
        signal = meter.marker(1, 48000); pcm[17000:17000 + len(signal)] = signal
        result = meter.measure_marker(pcm, 2, 48000, 0, 250_000_000)
        self.assertEqual(result['status'], 'low_correlation', result)

    def test_silence_and_noise_are_rejected(self):
        for pcm in [np.zeros(96000), np.random.default_rng(4).normal(0, .01, 96000)]:
            result = meter.measure_marker(pcm, 7, 48000, 0, 250_000_000)
            self.assertIn(result['status'], ['missing_signal', 'low_correlation'])
            self.assertNotIn('delay_ms', result)

    def test_duplicate_arrivals_are_not_silently_selected(self):
        pcm = np.zeros(96000); signal = meter.marker(4, 48000)
        for start in [17000, 25000]: pcm[start:start + len(signal)] += signal
        result = meter.measure_marker(pcm, 4, 48000, 0, 250_000_000)
        self.assertEqual(result['status'], 'ambiguous_arrival', result)

    def test_weak_later_echo_does_not_replace_the_dominant_arrival(self):
        pcm = np.zeros(96000); signal = meter.marker(4, 48000)
        pcm[17000:17000 + len(signal)] += signal
        pcm[25000:25000 + len(signal)] += .1 * signal
        result = meter.measure_marker(pcm, 4, 48000, 0, 250_000_000)
        self.assertEqual(result['status'], 'ok', result)
        self.assertEqual(result['sample_index'], 17000)

    def test_clipping_negative_delay_and_search_boundary_are_invalid(self):
        signal = meter.marker(4, 48000)
        clipped = np.zeros(96000); clipped[17000:17000 + len(signal)] = np.clip(signal * 150, -1, 1)
        result = meter.measure_marker(clipped, 4, 48000, 0, 250_000_000)
        self.assertEqual(result['status'], 'clipped_signal', result)
        early = np.zeros(96000); early[11520:11520 + len(signal)] = signal
        self.assertEqual(meter.measure_marker(early, 4, 48000, 0, 250_000_000)['status'], 'negative_delay')
        boundary = np.zeros(96000); boundary[60000:60000 + len(signal)] = signal
        self.assertEqual(meter.measure_marker(boundary, 4, 48000, 0, 250_000_000)['status'], 'search_boundary')

    def test_truncated_capture_is_not_clamped_to_available_data(self):
        result = meter.measure_marker(np.zeros(1000), 0, 48000, 0, 250_000_000)
        self.assertEqual(result['status'], 'truncated_search')

    def test_invalid_pcm_and_empty_reference_fail_clearly(self):
        for bad in [np.full(100, np.nan), np.full(100, np.inf), np.zeros((100, 2))]:
            with self.assertRaises(ValueError): meter.find_marker(bad, np.arange(5), 48000, 0, 10)
        with self.assertRaises(ValueError): meter.find_marker(np.zeros(100), np.ones(5), 48000, 0, 10)

    def test_percentiles_use_pairs_not_difference_of_percentiles(self):
        direct = [{'marker_id': i, 'status': 'ok', 'delay_ms': value} for i, value in enumerate([100., 0., 50.])]
        processed = [{'marker_id': i, 'status': 'ok', 'delay_ms': value} for i, value in enumerate([110., 20., 80.])]
        result = meter.summarize_pairs([0, 1, 2], direct, processed)
        self.assertTrue(result['complete'])
        self.assertEqual(result['added_delay_ms']['p50'], 20)
        self.assertAlmostEqual(result['added_delay_ms']['p95'], 29)
        self.assertAlmostEqual(result['added_delay_ms']['p99'], 29.8)
        self.assertFalse(result['physical_latency_verified'])

    def test_missing_and_ambiguous_pairs_keep_the_original_denominator(self):
        direct = [{'marker_id': i, 'status': 'ok', 'delay_ms': 10.} for i in range(3)]
        processed = [{'marker_id': 0, 'status': 'ok', 'delay_ms': 110.},
                     {'marker_id': 2, 'status': 'ambiguous_arrival'}]
        result = meter.summarize_pairs([0, 1, 2], direct, processed)
        self.assertFalse(result['complete'])
        self.assertEqual(result['expected_pairs'], 3)
        self.assertEqual(result['valid_pairs'], 1)
        self.assertIsNone(result['added_delay_ms'])

    def test_duplicate_ids_or_nonfinite_delays_are_rejected(self):
        row = {'marker_id': 1, 'status': 'ok', 'delay_ms': 10.}
        with self.assertRaises(ValueError): meter.summarize_pairs([1], [row, row], [row])
        with self.assertRaises(ValueError): meter.summarize_pairs([1, 1], [row], [row])
        with self.assertRaises(ValueError): meter.summarize_pairs([1], [row], [{**row, 'delay_ms': float('nan')}])


if __name__ == '__main__':
    unittest.main()
