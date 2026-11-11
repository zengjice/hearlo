import unittest
import numpy as np

from features import BINS, HOP, StreamingFeatures, extract
from native_features import NativeFeatures
from native_frontend import NativeAnalysis, NativeCapture


class NativeFeatureTests(unittest.TestCase):
    def test_matches_frozen_python_feature_definition(self):
        rng = np.random.default_rng(24)
        t = np.arange(16000, dtype=np.float64) / 16000
        signals = [np.zeros(16000, dtype=np.float32), np.ones(16000, dtype=np.float32),
                   rng.normal(0, .15, 16000).astype(np.float32)]
        signals += [(amplitude * np.sin(2 * np.pi * hz * t)).astype(np.float32)
                    for amplitude in (1e-6, .001, .7) for hz in (60, 1000, 7600, 7999)]
        impulse = np.zeros(16000, dtype=np.float32)
        impulse[[0, 159, 160, 319, 320, 8001]] = [1, -.5, .7, .2, -1, .8]
        signals.append(impulse)
        with NativeFeatures() as native:
            for audio in signals:
                native.reset()
                result = native.push(audio)
                python = StreamingFeatures()
                online = np.stack([python.push(block) for block in audio.reshape(-1, HOP)])
                np.testing.assert_allclose(result, online, atol=2e-5, rtol=2e-5)
                np.testing.assert_allclose(result, extract(audio), atol=2e-5, rtol=2e-5)

    def test_awkward_chunks_and_reset_preserve_causal_frame_boundaries(self):
        audio = np.random.default_rng(9).normal(0, .1, 4807).astype(np.float32)
        with NativeFeatures() as native:
            whole = native.push(audio)
            native.reset()
            pieces = [native.push(audio[i:i + 86]) for i in range(0, len(audio), 86)]
            np.testing.assert_array_equal(np.concatenate(pieces), whole)
            self.assertEqual(whole.shape, (len(audio) // HOP, BINS))
            native.reset()
            silence = native.push(np.zeros(2 * HOP, dtype=np.float32))
            np.testing.assert_allclose(silence, np.log(np.float32(1e-8)), atol=1e-6, rtol=0)
            changed = audio.copy()
            changed[2407:] = .6
            native.reset()
            np.testing.assert_array_equal(native.push(changed)[:15], whole[:15])

    def test_native_resampling_chain_matches_python_after_discontinuity(self):
        rng = np.random.default_rng(7)
        for rate in (44100, 48000):
            audio = rng.normal(0, .1, (rate // 2, 2)).astype(np.float32)
            with NativeCapture(rate, 2) as capture, NativeAnalysis(2) as analysis, NativeFeatures() as native:
                for epoch in (1, 2):
                    capture.reset()
                    analysis.reset(epoch)
                    native.reset()
                    samples, features = [], []
                    for offset in range(0, len(audio), 257):
                        block = analysis.push(capture.push(audio[offset:offset + 257]))
                        samples.append(block)
                        features.append(native.push(block))
                    np.testing.assert_allclose(np.concatenate(features), extract(np.concatenate(samples)), atol=2e-5, rtol=2e-5)

    def test_rejects_wrong_format_without_consuming_history(self):
        with NativeFeatures() as native:
            for audio in (np.zeros(160), np.zeros((160, 2), dtype=np.float32),
                          np.zeros(320, dtype=np.float32)[::2], np.float32(0)):
                with self.assertRaises(ValueError):
                    native.push(audio)
            self.assertEqual(native.push(np.zeros(159, dtype=np.float32)).shape, (0, BINS))
            self.assertEqual(native.push(np.zeros(1, dtype=np.float32)).shape, (1, BINS))


if __name__ == "__main__":
    unittest.main()
