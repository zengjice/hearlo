import unittest
import numpy as np
import torch

from features import BINS, HOP, StreamingFeatures, extract
from model import CONTEXT, FillerTCN
from native_render import assess, decisions, load_core, render_gain
from native_frontend import NativeAnalysis, NativeCapture, NativeRateConverter


class CausalityTests(unittest.TestCase):
    def test_native_output_conversion_matches_chunks_and_clears_history(self):
        audio = np.random.default_rng(17).normal(0, .1, (960, 2)).astype(np.float32)
        with NativeRateConverter(48000, 44100, 2) as converter:
            whole = converter.push(audio)
            self.assertEqual(whole.shape, (882, 2))
            converter.reset()
            chunks = [converter.push(audio[i:i + 1]) for i in range(len(audio))]
            self.assertTrue(any(len(chunk) == 0 for chunk in chunks))
            np.testing.assert_array_equal(np.concatenate(chunks), whole)
            converter.reset()
            np.testing.assert_array_equal(converter.push(np.zeros_like(audio)), np.zeros_like(whole))
        with NativeRateConverter(44100, 44100, 2) as converter:
            np.testing.assert_array_equal(converter.push(audio), audio)
        with self.assertRaises(ValueError):
            NativeRateConverter(48000, 16000, 2)

    def test_44k_capture_chains_without_future_leakage_or_stereo_loss(self):
        audio = np.random.default_rng(7).normal(0, .1, (441 * 30, 2)).astype(np.float32)
        def extract_native(samples):
            extractor = StreamingFeatures()
            result = []
            with NativeCapture(44100, 2) as capture, NativeAnalysis(2) as analysis:
                for block in samples.reshape(-1, 441, 2):
                    normalized = capture.push(block)
                    self.assertEqual(normalized.shape, (480, 2))
                    result.append(extractor.push(analysis.push(normalized)))
            return np.stack(result)
        original = extract_native(audio)
        audio[441 * 15:] += .5
        np.testing.assert_array_equal(original[:15], extract_native(audio)[:15])
        with NativeCapture(48000, 2) as capture:
            np.testing.assert_array_equal(capture.push(audio), audio)
        with NativeCapture(44100, 2) as capture:
            capture.push(audio[:71])
            capture.reset()
            np.testing.assert_array_equal(capture.push(np.zeros((441, 2), dtype=np.float32)), np.zeros((480, 2)))
            with self.assertRaises(ValueError):
                capture.push(audio[:, 0])
        with self.assertRaises(ValueError):
            NativeCapture(16000, 2)

    def test_native_frontend_preserves_feature_history_under_future_changes(self):
        audio = np.random.default_rng(6).normal(0, .1, (480 * 30, 2)).astype(np.float32)
        def extract_native(samples):
            extractor = StreamingFeatures()
            with NativeAnalysis(2) as analysis:
                return np.stack([extractor.push(analysis.push(block)) for block in samples.reshape(-1, 480, 2)])
        original = extract_native(audio)
        audio[480 * 15:] += .5
        np.testing.assert_array_equal(original[:15], extract_native(audio)[:15])

    def test_native_frontend_mapping_and_48k_gain_share_source_coordinates(self):
        p = np.tile([.99, .005, .003, .001, .001], (60, 1))
        p[10:35] = [.002, .002, .99, .003, .003]
        ready = (np.arange(60) + 1) * .01 + .001
        core = load_core()
        with NativeAnalysis(2, epoch=5, library=core) as analysis:
            analysis.push(np.zeros((60 * 480, 2), dtype=np.float32))
            spans = []
            for span in decisions(p, ready, .9):
                mapped = analysis.map_interval(span["start"], span["end"])
                self.assertIsNotNone(mapped)
                spans.append({**span, "start": mapped[0], "end": mapped[1]})
            self.assertIsNone(analysis.map_interval(0, 32))
            self.assertIsNone(analysis.map_interval(100, 200, epoch=4))
            self.assertIsNone(analysis.map_interval(100, 9601))
            self.assertIsNone(analysis.map_interval(100, 2**64 + 200))
            analysis.reset(6)
            self.assertIsNone(analysis.map_interval(100, 200, epoch=5))
        gain = render_gain(60 * 480, spans, core, sample_rate=48000)
        self.assertGreater(np.count_nonzero(gain < .5), 3000)
        np.testing.assert_array_equal(gain[:10 * 480 - 96], np.ones(10 * 480 - 96))
        np.testing.assert_array_equal(gain[35 * 480 - 96:], np.ones(25 * 480 + 96))
        with self.assertRaises(ValueError):
            render_gain(100, [], core, sample_rate=100)

    def test_online_and_batched_features_have_identical_past(self):
        audio = np.random.default_rng(5).normal(0, .1, HOP * 80).astype(np.float32)
        stream = StreamingFeatures()
        online = np.stack([stream.push(block) for block in audio.reshape(-1, HOP)])
        np.testing.assert_allclose(online, extract(audio), atol=2e-5, rtol=2e-5)
        changed = audio.copy()
        changed[HOP * 40:] *= -4
        np.testing.assert_array_equal(extract(audio)[:40], extract(changed)[:40])

    def test_model_future_cannot_change_past_and_bounded_history_matches(self):
        torch.manual_seed(3)
        model = FillerTCN(np.zeros(BINS), np.ones(BINS), width=8).eval()
        features = torch.randn(1, BINS, 100)
        with torch.no_grad():
            expected = model(features)
            changed = features.clone()
            changed[:, :, 70:] += 20
            torch.testing.assert_close(expected[:, :, :70], model(changed)[:, :, :70], rtol=0, atol=0)
            torch.testing.assert_close(expected[:, :, -1], model(features[:, :, -CONTEXT:])[:, :, -1])

    def test_native_core_late_results_leave_samples_unchanged(self):
        core = load_core()
        self.assertEqual(core.hearlo_replay_create(0, 100, 80, 160), None)
        late = [{"start": 0, "end": 1600, "available_at": .3, "gain": .1}]
        np.testing.assert_array_equal(render_gain(8000, late, core), np.ones(8000))

    def test_bounded_decisions_stop_without_an_end_event(self):
        p = np.tile([.99, .005, .003, .001, .001], (60, 1))
        p[10:35] = [.002, .002, .99, .003, .003]
        ready = (np.arange(60) + 1) * .01 + .001
        spans = decisions(p, ready, .9)
        self.assertTrue(all(span["end"] <= round(span["available_at"] * 16000) for span in spans))
        gain = render_gain(60 * HOP, spans)
        self.assertGreater(np.count_nonzero(gain < .5), 1000)
        np.testing.assert_array_equal(gain[:10 * HOP], np.ones(10 * HOP))
        np.testing.assert_array_equal(gain[35 * HOP:], np.ones(25 * HOP))

    def test_normal_speech_overlap_prevents_clean_coverage_credit(self):
        labels = np.zeros(100, dtype=np.int64)
        labels[20:70] = 2
        normal = labels == 0
        gain = np.ones(100 * HOP, dtype=np.float32)
        gain[20 * HOP:70 * HOP] = .1
        events = [{"start": .2, "end": .7}]
        self.assertEqual(assess(gain, labels, events, normal)["provisionally_clean_effective_events"], 1)
        normal[30:40] = True  # Another speaker overlaps the filler.
        result = assess(gain, labels, events, normal)
        self.assertEqual(result["events_with_half_attenuated"], 1)
        self.assertEqual(result["provisionally_clean_effective_events"], 0)
        self.assertGreater(result["normal_speech_attenuated_seconds"], 0)

    def test_uncertain_audio_overlap_is_separate_from_normal_word_damage(self):
        labels = np.zeros(100, dtype=np.int64)
        labels[20:70] = 2
        normal = labels == 0
        uncertain = np.zeros(100, dtype=bool)
        uncertain[30:40] = True
        gain = np.ones(100 * HOP, dtype=np.float32)
        gain[20 * HOP:70 * HOP] = .1
        events = [{"start": .2, "end": .7}]
        result = assess(gain, labels, events, normal, uncertain)
        self.assertEqual(result["events_with_half_attenuated"], 1)
        self.assertEqual(result["provisionally_clean_effective_events"], 0)
        self.assertEqual(result["normal_speech_attenuated_seconds"], 0)
        self.assertAlmostEqual(result["uncertain_audio_attenuated_seconds"], .1)
        self.assertTrue(result["uncertain_annotation_mask_available"])
        self.assertFalse(assess(gain, labels, events, normal)["uncertain_annotation_mask_available"])


if __name__ == "__main__":
    unittest.main()
