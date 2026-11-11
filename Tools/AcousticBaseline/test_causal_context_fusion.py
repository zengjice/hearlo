import unittest

import numpy as np
import torch

from causal_context_fusion import CausalContextFusion, action_targets, context_indices, gather_context
from model import CONTEXT, FillerTCN
from train_causal_context_fusion import batch, sampling_plan


class CausalContextFusionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(24)

    def test_return_time_not_frame_time_controls_context_access(self):
        ready = np.array([.43, .43, .45, .47])
        now = np.array([.20, .42, .43, .44, .45, .46, .47])
        indices = context_indices(ready, now)
        np.testing.assert_array_equal(indices, [-1, -1, 1, 1, 2, 2, 3])
        features = np.repeat(np.arange(4, dtype=np.float32)[:, None], 640, axis=1)
        actual = gather_context(features, indices, now)
        np.testing.assert_array_equal(actual[:2], 0)
        np.testing.assert_array_equal(actual[2:, 0], [1, 1, 2, 2, 3])
        np.testing.assert_allclose(actual[2:, 640], now[2:] - (indices[2:] + 1) * .08)
        np.testing.assert_array_equal(actual[2:, 641], 1)

    def test_future_native_values_and_arrivals_cannot_change_past_context(self):
        ready = np.array([.12, .20, .28, .36])
        now = np.arange(1, 31) / 100
        features = np.random.default_rng(24).normal(size=(4, 640)).astype(np.float32)
        before = gather_context(features, context_indices(ready, now), now)
        features[2:] *= -100
        changed = gather_context(features, context_indices(ready, now), now)
        np.testing.assert_array_equal(before[now < .28], changed[now < .28])
        delayed = ready.copy(); delayed[2:] += 10
        np.testing.assert_array_equal(context_indices(ready, now[now < .28]),
                                      context_indices(delayed, now[now < .28]))

    def test_causal_acoustics_and_chunked_outputs_match(self):
        state = FillerTCN(np.zeros(40), np.ones(40), 8).state_dict()
        model = CausalContextFusion(state, True).eval()
        acoustics, context = torch.randn(1, 40, 180), torch.randn(1, 642, 180)
        with torch.inference_mode():
            expected = model(acoustics, context)
            future = acoustics.clone(); future[:, :, 90:] *= -50
            future_context = context.clone(); future_context[:, :, 90:] *= -50
            torch.testing.assert_close(model(future, future_context)[:, :, :90], expected[:, :, :90], rtol=0, atol=0)
            pieces = []
            for start in range(0, 180, 37):
                left, end = max(0, start - CONTEXT + 1), min(180, start + 37)
                pieces.append(model(acoustics[:, :, left:end], context[:, :, start:end]))
            torch.testing.assert_close(torch.cat(pieces, dim=2), expected, rtol=2e-5, atol=2e-6)

    def test_acoustic_control_ignores_context_and_preserves_pretrained_trunk(self):
        state = FillerTCN(np.zeros(40), np.ones(40), 8).state_dict()
        model = CausalContextFusion(state, False).eval()
        for name, value in model.acoustic.state_dict().items():
            torch.testing.assert_close(value, state[name], rtol=0, atol=0)
        x, c = torch.randn(2, 40, 70), torch.randn(2, 642, 8)
        with torch.inference_mode():
            torch.testing.assert_close(model(x, c), model(x, -100 * c), rtol=0, atol=0)

    def test_protected_and_ignored_targets_remain_keep_or_ignored(self):
        labels = np.array([2, 3, 2, 0, 1, -100])
        normal = np.array([False, True, False, False, False, False])
        uncertain = np.array([False, False, True, False, False, False])
        np.testing.assert_array_equal(action_targets(labels, normal, uncertain), [1, 0, 0, 0, 0, -100])

    def test_unordered_and_future_coordinates_are_rejected(self):
        with self.assertRaises(ValueError):
            context_indices(np.array([.2, .1]), np.array([.3]))
        with self.assertRaises(ValueError):
            gather_context(np.zeros((2, 640), np.float32), np.array([1]), np.array([.1]))

    def test_sampling_is_fixed_and_training_only(self):
        row = {'source': {'split': 'train'}, 'actions': np.zeros(400, np.int64)}
        config = {'epochs': 2, 'steps': 2, 'batch': 2, 'chunk': 32, 'seed': 24}
        a, b = sampling_plan([row], config), sampling_plan([row], config)
        np.testing.assert_array_equal(a, b)
        self.assertTrue(np.all(a[..., 1] >= CONTEXT - 1))
        self.assertTrue(np.all(a[..., 1] + config['chunk'] <= 400))
        row['source']['split'] = 'development'
        with self.assertRaises(ValueError):
            sampling_plan([row], config)

    def test_crop_contains_past_acoustics_and_only_returned_context(self):
        now = (np.arange(200) + 1) / 100
        ready = (np.arange(25) + 1) * .08 + .04
        row = {'acoustics': np.repeat(np.arange(200, dtype=np.float32)[:, None], 40, axis=1),
               'native': np.repeat(np.arange(25, dtype=np.float32)[:, None], 640, axis=1),
               'context_indices': context_indices(ready, now), 'decision_at': now,
               'actions': (np.arange(200) % 2).astype(np.int64)}
        x, c, y = batch([row], np.array([[0, 80]]), 32, 'cpu')
        np.testing.assert_array_equal(x[0, 0], np.arange(80 - CONTEXT + 1, 112))
        np.testing.assert_array_equal(y[0], row['actions'][80:112])
        np.testing.assert_array_equal(c[0, 0], row['context_indices'][80:112])
        self.assertTrue(np.all(ready[row['context_indices'][80:112]] <= now[80:112]))


if __name__ == '__main__':
    unittest.main()
