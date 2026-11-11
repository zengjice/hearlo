import importlib.util
import unittest

import numpy as np
import torch

if importlib.util.find_spec("transformers") is None:
    raise unittest.SkipTest("Install requirements-pretrained.txt for the pretrained experiment")

from transformers import HubertConfig, HubertModel, WavLMConfig, WavLMModel

from finetune_pretrained import eligible_windows, train_contextual_layers
from train_pretrained import LinearHead


class PartialFinetuningTests(unittest.TestCase):
    def test_sampling_excludes_unlabeled_and_incomplete_context(self):
        labels = np.zeros(900, dtype=np.int64)
        labels[400:600] = -100
        rows = [{"targets": labels}]
        audio = [np.zeros(900 * 320 + 80, dtype=np.float32)]
        candidates = eligible_windows(rows, audio)
        self.assertEqual([row[1] for row in candidates], [200, 600])
        labels[:] = -100
        with self.assertRaises(ValueError):
            eligible_windows(rows, audio)

    def test_optimizer_changes_context_layers_but_not_frozen_convolution(self):
        self.check_optimizer_updates(HubertConfig, HubertModel)

    def test_wavlm_optimizer_preserves_frozen_convolution(self):
        self.check_optimizer_updates(WavLMConfig, WavLMModel)

    def check_optimizer_updates(self, config_type, model_type):
        torch.manual_seed(7)
        config = config_type(hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                              num_attention_heads=2, conv_dim=[8] * 7, num_conv_pos_embeddings=4,
                              num_conv_pos_embedding_groups=2, apply_spec_augment=False)
        encoder = model_type(config)
        train_contextual_layers(encoder)
        head = LinearHead(np.zeros(8), np.ones(8))
        frozen = {name: value.clone() for name, value in encoder.feature_extractor.state_dict().items()}
        projection_before = encoder.feature_projection.projection.weight.detach().clone()
        parameters = [p for p in encoder.parameters() if p.requires_grad] + list(head.parameters())
        optimizer = torch.optim.AdamW(parameters, lr=.001)
        waveform = torch.randn(2, 16000)
        self.assertFalse(encoder.feature_extractor(waveform).requires_grad)
        logits = head(encoder(waveform).last_hidden_state).transpose(1, 2)
        targets = torch.zeros((2, logits.shape[-1]), dtype=torch.long)
        targets[:, 10:20] = 2
        loss = torch.nn.functional.cross_entropy(logits, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1, error_if_nonfinite=True)
        optimizer.step()
        self.assertFalse(torch.equal(projection_before, encoder.feature_projection.projection.weight))
        self.assertTrue(all(p.grad is None for p in encoder.feature_extractor.parameters()))
        for name, value in encoder.feature_extractor.state_dict().items():
            self.assertTrue(torch.equal(value, frozen[name]))


if __name__ == "__main__":
    unittest.main()
