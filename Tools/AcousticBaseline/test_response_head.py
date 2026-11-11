import unittest

import numpy as np
import torch

from response_head import action_probabilities, initial_head, pair_mask, training_targets


class ResponseHeadTests(unittest.TestCase):
    def test_pair_masks_do_not_promote_an_odd_tail(self):
        mask = np.array([True, False, True, True, True])
        np.testing.assert_array_equal(pair_mask(mask, True), [False, True, False])
        np.testing.assert_array_equal(pair_mask(mask, False), [True, True, False])

    def test_conflicts_are_excluded_from_all_arms_without_changing_base_labels(self):
        labels = np.array([0, 0, 2, 2, 0, 1, -100, 0, 0])
        saved = labels.copy()
        side = {'eligible_backchannel_mask': np.array([1, 1, 0, 0, 0, 0, 0, 0, 1], bool),
                'backchannel_filler_conflict_mask': np.array([0, 0, 1, 0, 0, 0, 0, 0, 0], bool),
                'speaker_overlap_mask': np.zeros(9, bool)}
        targets, _ = training_targets(labels, np.ones(9, bool), np.zeros(9, bool), side, np.random.default_rng(25))
        np.testing.assert_array_equal(targets['binary'], [0, -100, 0, -100, -100])
        np.testing.assert_array_equal(targets['response'], [2, -100, 0, -100, -100])
        np.testing.assert_array_equal(labels, saved)
        for y in targets.values():
            np.testing.assert_array_equal(y < 0, targets['binary'] < 0)

    def test_random_control_preserves_counts_and_only_subdivides_safe_normal_words(self):
        labels = np.zeros(200, int)
        labels[150:] = 2
        side = {'eligible_backchannel_mask': np.arange(200) < 20,
                'backchannel_filler_conflict_mask': np.zeros(200, bool),
                'speaker_overlap_mask': np.arange(200) >= 140}
        args = (labels, np.ones(200, bool), np.zeros(200, bool), side)
        targets, pool = training_targets(*args, np.random.default_rng(25))
        again, _ = training_targets(*args, np.random.default_rng(25))
        self.assertEqual(pool, 70)
        self.assertEqual(int((targets['response'] == 2).sum()), 10)
        np.testing.assert_array_equal(np.bincount(targets['response']), np.bincount(targets['random_control']))
        self.assertTrue(np.all(np.flatnonzero(targets['random_control'] == 2) < 70))
        self.assertFalse(np.array_equal(targets['response'], targets['random_control']))
        for arm in targets:
            np.testing.assert_array_equal(targets[arm], again[arm])

    def test_keep_subdivision_preserves_initial_filler_distribution(self):
        torch.manual_seed(24)
        state = torch.nn.Linear(7, 2).state_dict()
        original = {k: v.clone() for k, v in state.items()}
        inputs = torch.randn(40, 7)
        heads = {arm: initial_head(state, arm, .02) for arm in ['binary', 'response', 'random_control']}
        probabilities = {arm: action_probabilities(head(inputs).softmax(-1).detach().numpy()) for arm, head in heads.items()}
        np.testing.assert_allclose(probabilities['binary'], probabilities['response'], atol=2e-7, rtol=2e-6)
        for k in state:
            self.assertTrue(torch.equal(state[k], original[k]))
        for k, v in heads['response'].state_dict().items():
            self.assertTrue(torch.equal(v, heads['random_control'].state_dict()[k]))

    def test_subtype_gradient_changes_shared_decision_parameters(self):
        torch.manual_seed(24)
        state = torch.nn.Linear(7, 2).state_dict()
        head = initial_head(state, 'response', .02)
        loss = torch.nn.functional.cross_entropy(head(torch.randn(8, 7)), torch.full((8,), 2))
        loss.backward()
        self.assertTrue(torch.isfinite(head.weight.grad).all())
        self.assertTrue(torch.all(head.weight.grad.norm(dim=1) > 0))


if __name__ == '__main__':
    unittest.main()
