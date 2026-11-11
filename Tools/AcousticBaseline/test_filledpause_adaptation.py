import importlib.util
import unittest

import numpy as np
import torch

if importlib.util.find_spec('transformers') is None:
    raise unittest.SkipTest('Install requirements-pretrained.txt for this research experiment')

from adapt_filledpause_head import author_head, paired_action_targets


class FilledPauseAdaptationTests(unittest.TestCase):
    def test_uncertainty_is_keep_action_without_rewriting_source(self):
        source = np.array([0, 1, 1, 1, 2, 3, 4, 4, 0, 2])
        before = source.copy()
        np.testing.assert_array_equal(paired_action_targets(source), [0, 0, 1, 1, -100])
        np.testing.assert_array_equal(source, before)

    def test_ignored_boundaries_and_partial_tail_remain_excluded(self):
        source = np.array([-100, 0, 1, -100, -100, -100, 2, 2, 3])
        np.testing.assert_array_equal(paired_action_targets(source), [-100, -100, -100, 1, -100])

    def test_author_initialization_preserves_logits_and_source_tensors(self):
        state = {'weight': torch.tensor([[1., -2., 3.], [-2., 1., .5]]), 'bias': torch.tensor([.1, -.2])}
        source = {k: v.clone() for k, v in state.items()}
        head = author_head(state)
        x = torch.tensor([[.2, -.3, .4], [.4, .5, -.1]])
        torch.testing.assert_close(head(x), torch.nn.functional.linear(x, state['weight'], state['bias']), rtol=0, atol=0)
        optimizer = torch.optim.SGD(head.parameters(), lr=.1)
        torch.nn.functional.cross_entropy(head(x), torch.tensor([0, 1])).backward()
        optimizer.step()
        self.assertFalse(torch.equal(head.weight, source['weight']))
        for k, v in state.items():
            torch.testing.assert_close(v, source[k], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
