import importlib.util
import unittest

import numpy as np

if importlib.util.find_spec("transformers") is None:
    raise unittest.SkipTest("Install requirements-pretrained.txt for the pretrained experiment")

from pretrained_features import expand_probabilities, input_window, pair_labels, windows
from train_pretrained import choose_candidate


class PretrainedCoordinatesTests(unittest.TestCase):
    def test_no_boundary_or_partial_frame_training_labels(self):
        labels = np.array([0, 0, 2, 3, -100, -100, 1, 1, 2])
        np.testing.assert_array_equal(pair_labels(labels), [0, -100, -100, 1, -100])
        np.testing.assert_array_equal(labels, [0, 0, 2, 3, -100, -100, 1, 1, 2])

    def test_chunks_cover_source_without_compression(self):
        frames = 451
        audio = np.arange(frames * 320, dtype=np.float32)
        recovered = []
        for start, end, left, right in windows(frames):
            segment = input_window(audio, left, right)
            self.assertEqual((len(segment) - 400) // 320 + 1, right - left)
            recovered.extend(segment[(np.arange(start, end) - left) * 320])
        np.testing.assert_array_equal(recovered, audio[::320])
        self.assertEqual(list(windows(frames))[0], (0, 200, 0, 250))
        self.assertEqual(list(windows(frames))[-1], (400, 451, 350, 451))
        self.assertTrue(np.all(input_window(audio, 350, 451)[-80:] == 0))

    def test_probability_expansion_preserves_odd_tail(self):
        p = np.eye(3, dtype=np.float32)
        np.testing.assert_array_equal(expand_probabilities(p, 5), p[[0, 0, 1, 1, 2]])
        with self.assertRaises(ValueError):
            expand_probabilities(p, 7)

    def test_checkpoint_selection_respects_protection_constraint(self):
        def candidate(epoch, loss, clean, risk, threshold):
            return {"epoch": epoch, "development_loss": loss, "report": {"threshold_results": [
                {"provisionally_clean_effective_events": clean,
                 "normal_speech_overlap_runs_per_hour": risk, "threshold": threshold}]}}
        high_coverage_unsafe = candidate(1, .1, 70, 10, .5)
        safe = candidate(2, .3, 12, .5, .8)
        lower_loss_less_coverage = candidate(3, .2, 8, 0, .9)
        self.assertEqual(choose_candidate([high_coverage_unsafe, safe, lower_loss_less_coverage])["epoch"], 2)
        self.assertIsNone(choose_candidate([high_coverage_unsafe]))
        tied_better_loss = candidate(4, .2, 12, 0, .95)
        self.assertEqual(choose_candidate([safe, tied_better_loss])["epoch"], 4)


if __name__ == "__main__":
    unittest.main()
