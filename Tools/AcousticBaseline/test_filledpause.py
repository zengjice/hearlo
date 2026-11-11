import importlib.util
import unittest

import numpy as np

if importlib.util.find_spec('transformers') is None:
    raise unittest.SkipTest('Install requirements-pretrained.txt for this research experiment')

from transformers import SeamlessM4TFeatureExtractor
from evaluate_filledpause import input_window, renderer_probabilities
from native_render import decisions
from pretrained_features import expand_probabilities, windows


class FilledPauseCoordinatesTests(unittest.TestCase):
    def test_actual_author_frontend_has_all_pairs_without_padding_features(self):
        processor = SeamlessM4TFeatureExtractor(padding_value=1, stride=2)
        audio = np.random.default_rng(24).normal(0, .01, 451 * 320).astype(np.float32)
        recovered = []
        for start, end, left, right in windows(451):
            segment = input_window(audio, left, right)
            inputs = processor(segment, sampling_rate=16000, return_tensors='np')
            self.assertEqual(inputs.input_features.shape, (1, right - left, 160))
            self.assertTrue(inputs.attention_mask.all())
            self.assertTrue(np.isfinite(inputs.input_features).all())
            recovered.extend(segment[(np.arange(start, end) - left) * 320])
        np.testing.assert_array_equal(recovered, audio[::320])
        self.assertTrue(np.all(input_window(audio, 350, 451)[-240:] == 0))

    def test_binary_mapping_preserves_filler_confidence_and_negative_winner(self):
        binary = np.array([[.6, .4], [.1, .9], [.1, .9]], dtype=np.float32)
        p = renderer_probabilities(expand_probabilities(binary, 5))
        np.testing.assert_allclose(p.sum(1), 1)
        spans = decisions(p, np.arange(1, 6) * .01, .8)
        self.assertEqual(len(spans), 1)
        self.assertEqual((spans[0]['start'], spans[0]['end']), (320, 800))
        self.assertEqual(decisions(p, np.arange(1, 6) * .01, .95), [])

    def test_frontend_normalization_uses_future_audio(self):
        processor = SeamlessM4TFeatureExtractor(padding_value=1, stride=2)
        audio = np.random.default_rng(1).normal(0, .02, 16000).astype(np.float32)
        altered = audio.copy()
        altered[8000:] *= .1
        first = processor(audio, sampling_rate=16000, return_tensors='np').input_features
        second = processor(altered, sampling_rate=16000, return_tensors='np').input_features
        self.assertGreater(float(np.abs(first[:, :10] - second[:, :10]).max()), .01)


if __name__ == '__main__':
    unittest.main()
