import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from native_render import load_core
from native_stream_head import NativeStreamHead
from train_native_stream_head import infer, learning_rate_factor, score, training_pool


class NativeStreamTrainingTests(unittest.TestCase):
    def test_normalization_excludes_unlabeled_rows_and_rejects_development(self):
        row = {'source': {'session': 'train', 'split': 'train'},
               'features': np.repeat(np.array([[1.], [3.], [999.]], dtype=np.float32), 640, axis=1),
               'targets': np.array([[0] * 8, [1] * 8, [-100] * 8])}
        x, y, mean, std, origins = training_pool([row])
        np.testing.assert_array_equal(mean, np.full(640, 2))
        np.testing.assert_array_equal(std, np.ones(640))
        self.assertEqual(x.shape, (2, 640))
        self.assertEqual(y.shape, (2, 8))
        self.assertEqual(origins, [{'session': 'train', 'frames': [0, 1]}])
        row['source']['split'] = 'development'
        with self.assertRaises(ValueError):
            training_pool([row])

    def test_development_loss_skips_fully_ignored_batches(self):
        torch.set_num_threads(2)
        head = NativeStreamHead(np.zeros(640), np.ones(640), 'linear')
        with torch.no_grad():
            for parameter in head.parameters():
                parameter.zero_()
        x = torch.zeros(3, 640)
        y = torch.tensor([[-100] * 8, [0, 1, 0, -100, 0, 1, 1, -100], [1] * 8])
        probabilities, loss = infer(head, x, y, batch_size=1)
        np.testing.assert_array_equal(probabilities, np.full((3, 8, 2), .5))
        self.assertAlmostEqual(loss, math.log(2), places=6)

    def test_native_scoring_does_not_backdate_late_predictions(self):
        labels = np.zeros(200, dtype=np.int64)
        labels[30:130] = 2
        filler = (labels >= 2).astype(np.float32).reshape(25, 8)
        probabilities = np.stack((1 - filler, filler), axis=-1)
        row = {'source': {'session': 'synthetic', 'events': [{'start': .3, 'end': 1.3}]},
               'labels': labels, 'normal': labels == 0, 'uncertain': np.zeros(200, dtype=bool),
               'available_at': (np.arange(25) + 1) * .08 + .2}
        evaluation = {'thresholds': [.5], 'primary_extra_head_ipc_ms': 5, 'buffer_ms': 100}
        core = load_core(Path('build/local/libHearloReplayCore.dylib'))
        with tempfile.TemporaryDirectory() as temporary:
            result = score(probabilities, row, evaluation, core, Path(temporary) / 'predictions.npz')
        actual = result['threshold_results'][0]
        self.assertEqual(actual['long_label_events'], 1)
        self.assertEqual(actual['provisionally_clean_effective_events'], 0)
        self.assertEqual(actual['all_seconds_attenuated'], 0)

    def test_fixed_schedule_reaches_the_declared_floor(self):
        factors = [learning_rate_factor(step, 60) for step in range(60)]
        self.assertEqual(factors[0], 1)
        self.assertAlmostEqual(factors[-1], .1)
        self.assertTrue(all(a >= b for a, b in zip(factors, factors[1:])))


if __name__ == '__main__':
    unittest.main()
