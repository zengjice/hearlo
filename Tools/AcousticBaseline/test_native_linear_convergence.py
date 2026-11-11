import unittest

import numpy as np
import torch

from native_linear_convergence import binary_model, export_head, masked_loss, optimize
from native_stream_head import NativeStreamHead


class NativeLinearConvergenceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(24)

    def test_binary_parameterization_preserves_masked_two_class_loss(self):
        original = NativeStreamHead(np.zeros(640), np.ones(640), 'linear').double()
        features = torch.randn(17, 640, dtype=torch.float64)
        targets = torch.randint(0, 2, (17, 8))
        targets[:3, :5] = -100
        binary = binary_model(original.state_dict())
        expected = torch.nn.functional.cross_entropy(original(features).reshape(-1, 2), targets.reshape(-1), ignore_index=-100)
        self.assertAlmostEqual(float(masked_loss(binary(features), targets).detach()), float(expected.detach()), places=13)

    def test_full_batch_optimizer_recovers_imbalanced_class_priors(self):
        model = torch.nn.Linear(3, 8, dtype=torch.float64)
        features = torch.zeros(64, 3, dtype=torch.float64)
        targets = torch.zeros(64, 8, dtype=torch.int64)
        for i in range(8):
            targets[:i + 4, i] = 1
        targets[-3:, :4] = -100
        result = optimize(model, features, targets, {'lr': 1., 'max_iter': 200, 'max_eval': 400,
            'tolerance_grad': 1e-5, 'tolerance_change': 1e-12, 'history_size': 20, 'line_search_fn': 'strong_wolfe'})
        prior = (targets == 1).sum(0) / (targets != -100).sum(0)
        torch.testing.assert_close(model.bias.sigmoid().float(), prior, atol=1e-4, rtol=0)
        self.assertTrue(result['gradient_tolerance_met'])

    def test_float32_export_keeps_subframe_order_and_normalization(self):
        mean, std = np.linspace(-1, 1, 640, dtype=np.float32), np.full(640, 2., dtype=np.float32)
        model = torch.nn.Linear(640, 8, dtype=torch.float64)
        features = torch.randn(19, 640)
        normalized = ((features - torch.from_numpy(mean)) / torch.from_numpy(std)).double()
        with torch.no_grad():
            expected = model(normalized).sigmoid().float()
            actual = export_head(model, mean, std)(features).softmax(-1)[:, :, 1]
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)


if __name__ == '__main__':
    unittest.main()
