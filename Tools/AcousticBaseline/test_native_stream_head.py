import unittest

import numpy as np

from native_stream_head import expand_for_render, subframe_targets


class NativeStreamGridTests(unittest.TestCase):
    def test_protected_and_ignored_subframes_keep_their_positions(self):
        labels = np.array([2, 2, 2, 0, 1, -100, 3, 4, 0, 2, 1, 3, 0, 2, 2, -100, 2])
        normal = np.zeros(len(labels), dtype=bool)
        uncertain = np.zeros(len(labels), dtype=bool)
        normal[1] = True
        uncertain[2] = True
        targets = subframe_targets(labels, normal, uncertain, 2)
        np.testing.assert_array_equal(targets, [[1, 0, 0, 0, 0, -100, 1, 1], [0, 1, 0, 1, 0, 1, 1, -100]])

    def test_subframes_are_not_repeated_or_released_before_their_encoder_step(self):
        filler = np.arange(16, dtype=np.float32).reshape(2, 8) / 16
        probabilities = np.stack((1 - filler, filler), axis=-1)
        rendered, ready = expand_for_render(probabilities, np.array([.12, .2]), 19, 5)
        np.testing.assert_array_equal(rendered[:16, 2], filler.reshape(-1))
        np.testing.assert_allclose(ready[:16], [.125] * 8 + [.205] * 8)
        np.testing.assert_array_equal(rendered[16:], [[1, 0, 0]] * 3)
        self.assertTrue(np.all(np.isinf(ready[16:])))
        with self.assertRaises(ValueError):
            expand_for_render(probabilities, np.array([.2, .12]), 19, 5)
        with self.assertRaises(ValueError):
            expand_for_render(probabilities, np.array([.12, .2]), 19, -5)


if __name__ == '__main__':
    unittest.main()
