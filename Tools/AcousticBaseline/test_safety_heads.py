import importlib.util
import unittest

import numpy as np
import torch
from torch.nn import functional as F

if importlib.util.find_spec("transformers") is None:
    raise unittest.SkipTest("Install requirements-pretrained.txt for safety-head experiments")

from train_safety_heads import hard_normal_mask, merge_targets, merged_row, protected_loss


class SafetyHeadTests(unittest.TestCase):
    def test_merge_preserves_targets_unknowns_and_protection_masks(self):
        labels = np.array([-100, 0, 1, 2, 3, 4])
        normal = np.array([False, True, False, False, True, False])
        uncertain = np.array([False, False, True, False, False, False])
        row = {"labels": labels, "targets": labels.copy(), "normal": normal, "uncertain": uncertain}
        merged = merged_row(row)
        np.testing.assert_array_equal(merged["labels"], [-100, 0, 1, 2, 2, 2])
        np.testing.assert_array_equal(merge_targets(labels) >= 2, labels >= 2)
        np.testing.assert_array_equal(labels, [-100, 0, 1, 2, 3, 4])
        self.assertIs(merged["normal"], normal)
        self.assertIs(merged["uncertain"], uncertain)

    def test_hard_mining_excludes_boundary_uncertainty_and_short_runs(self):
        row = {"source": {"split": "train", "events": [{"start": .3, "end": .4}]},
               "labels": np.zeros(80, dtype=np.int64), "targets": np.zeros(40, dtype=np.int64),
               "normal": np.ones(80, dtype=bool), "uncertain": np.zeros(80, dtype=bool)}
        row["normal"][:2] = False
        row["uncertain"][68:70] = True
        p = np.tile([.1, .1, .8, 0, 0], (40, 1))
        p[3] = [.9, .1, 0, 0, 0]
        config = {"exclude_target_margin_ms": 200, "min_probability": .5, "min_run_frames_20ms": 3}
        original_normal = row["normal"].copy()
        mask = hard_normal_mask(row, p, config)
        np.testing.assert_array_equal(np.flatnonzero(mask), [30, 31, 32, 33, 35, 36, 37, 38, 39])
        np.testing.assert_array_equal(row["normal"], original_normal)
        for split in ["development", "pilot"]:
            with self.assertRaises(ValueError):
                hard_normal_mask({**row, "source": {**row["source"], "split": split}}, p, config)

    def test_extra_loss_weight_matches_repeated_examples(self):
        logits = torch.tensor([[.4, -.2, .8], [.1, .3, -.7], [.8, .9, .2]], requires_grad=True)
        labels = torch.tensor([0, 2, 1])
        weights = torch.tensor([1., 1.5, 4.])
        mask = torch.tensor([True, False, False])
        torch.testing.assert_close(protected_loss(logits, labels, weights, mask, 1),
                                   F.cross_entropy(logits, labels, weight=weights))
        repeated = torch.tensor([0, 0, 0, 0, 1, 2])
        weighted = protected_loss(logits, labels, weights, mask, 4)
        duplicated = F.cross_entropy(logits[repeated], labels[repeated], weight=weights)
        torch.testing.assert_close(weighted, duplicated)
        torch.testing.assert_close(torch.autograd.grad(weighted, logits, retain_graph=True)[0],
                                   torch.autograd.grad(duplicated, logits)[0])


if __name__ == "__main__":
    unittest.main()
