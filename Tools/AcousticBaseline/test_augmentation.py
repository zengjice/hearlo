import unittest
import numpy as np

from features import extract
from train import attenuate_features


class AttenuationTests(unittest.TestCase):
    def test_matches_attenuating_pcm_including_energy_floor(self):
        rng = np.random.default_rng(24)
        signals = [np.zeros(16000, dtype=np.float32)]
        signals += [rng.normal(0, level, 16000).astype(np.float32) for level in (1e-6, .001, .3)]
        original = np.stack([extract(audio).T for audio in signals])
        for db in (0, 6, 18, 24):
            actual = attenuate_features(original, np.full(len(signals), db))
            expected = np.stack([extract(audio * np.float32(10 ** (-db / 20))).T for audio in signals])
            np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)
            self.assertEqual(actual.dtype, np.float32)

    def test_gain_is_per_crop_and_does_not_mutate_cached_data(self):
        features = np.random.default_rng(12).normal(0, 3, (3, 40, 318)).astype(np.float32)
        original = features.copy()
        db = np.array([0, 6, 18])
        actual = attenuate_features(features, db)
        np.testing.assert_array_equal(features, original)
        np.testing.assert_array_equal(actual[0], features[0])
        expected = np.maximum(original - (db * np.log(10) / 10)[:, None, None], np.log(1e-8))
        np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6)


if __name__ == "__main__":
    unittest.main()
