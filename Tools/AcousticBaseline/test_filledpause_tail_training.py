import unittest

import numpy as np
import torch

from finetune_filledpause_tail import batch, eligible_windows, infer_row, learning_rate_factor


class TailTrainingTests(unittest.TestCase):
    def test_shared_schedule_has_fixed_warmup_and_floor(self):
        config = {'max_epochs': 20, 'steps_per_epoch': 100, 'warmup_steps': 100, 'minimum_lr_factor': .1}
        values = [learning_rate_factor(step, config) for step in range(2000)]
        self.assertAlmostEqual(values[0], .01)
        self.assertAlmostEqual(values[99], 1)
        self.assertAlmostEqual(values[100], 1)
        self.assertAlmostEqual(values[-1], .1)
        self.assertTrue(np.all(np.diff(values[:100]) > 0))
        self.assertTrue(np.all(np.diff(values[100:]) <= 0))

    def test_both_arms_share_targets_and_only_complete_context_is_trainable(self):
        config = {'central_frames': 4, 'context_frames': 1, 'minimum_valid_central_frames': 3}
        windows = [
            {'start': 1, 'end': 5, 'left': 0, 'right': 6, 'offset': 0, 'complete_source': True},
            {'start': 5, 'end': 9, 'left': 4, 'right': 10, 'offset': 6, 'complete_source': False},
            {'start': 9, 'end': 13, 'left': 8, 'right': 14, 'offset': 12, 'complete_source': True}]
        row = {'windows': windows, 'features': np.arange(18, dtype=np.float32)[:, None],
               'author_features': np.arange(14, dtype=np.float32)[:, None] + 100,
               'targets': np.array([-100, 0, 1, 0, 1, 0, 0, 0, 0, -100, -100, -100, 0, -100])}
        eligible = eligible_windows([row], config)
        self.assertEqual(eligible, [(0, 0)])
        prefix, y1 = batch([row], eligible, [0, 0], True)
        final, y2 = batch([row], eligible, [0, 0], False)
        np.testing.assert_array_equal(y1, y2)
        np.testing.assert_array_equal(y1[0], [0, 1, 0, 1])
        np.testing.assert_array_equal(prefix[0, :, 0], np.arange(6))
        np.testing.assert_array_equal(final[0, :, 0], np.arange(1, 5) + 100)

    def test_development_loss_ignores_fully_quarantined_windows(self):
        torch.manual_seed(24)
        tail = torch.nn.Module()
        tail.classifier = torch.nn.Linear(2, 2)
        features = np.arange(8, dtype=np.float32).reshape(4, 2)
        row = {'author_features': features, 'targets': np.array([-100, -100, 1, 0]),
               'windows': [{'start': 0, 'end': 2}, {'start': 2, 'end': 4}]}
        p, loss = infer_row(tail, row, False, 'cpu')
        with torch.no_grad():
            logits = tail.classifier(torch.from_numpy(features))
            expected = torch.nn.functional.cross_entropy(logits[2:], torch.tensor([1, 0])).item()
        self.assertAlmostEqual(loss, expected, places=6)
        np.testing.assert_allclose(p, logits.softmax(-1).numpy(), atol=1e-7)


if __name__ == '__main__':
    unittest.main()
