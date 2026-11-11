import unittest

import torch
from transformers import Wav2Vec2BertConfig, Wav2Vec2BertForAudioFrameClassification

from filledpause_tail import FilledPauseTail


class FilledPauseTailTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(24)
        config = Wav2Vec2BertConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=3,
                                  num_attention_heads=2, conv_depthwise_kernel_size=3,
                                  num_labels=2, position_embeddings_type='relative_key',
                                  apply_spec_augment=False, layerdrop=0.0)
        config._attn_implementation = 'eager'
        self.model = Wav2Vec2BertForAudioFrameClassification(config).eval().requires_grad_(False)
        self.tail = FilledPauseTail(config, 2).eval()
        self.tail.copy_from_author(self.model)

    def test_split_matches_full_model_including_all_context_positions(self):
        for frames in (17, 50):
            captured = []
            hook = self.model.wav2vec2_bert.encoder.layers[-2].register_forward_pre_hook(
                lambda module, args: captured.append(args[0].detach().clone()))
            try:
                with torch.no_grad():
                    expected = self.model(torch.randn(2, frames, 160), attention_mask=torch.ones(2, frames)).logits
                    actual = self.tail(captured[0])
            finally:
                hook.remove()
            torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-6)

    def test_only_selected_parameters_update_and_author_is_unchanged(self):
        author_before = {k: v.clone() for k, v in self.model.state_dict().items()}
        for encoder in (False, True):
            self.tail.copy_from_author(self.model)
            before = {k: v.clone() for k, v in self.tail.state_dict().items()}
            self.tail.enable_adaptation(encoder)
            optimizer = torch.optim.AdamW([p for p in self.tail.parameters() if p.requires_grad], lr=1e-3)
            optimizer.zero_grad()
            logits = self.tail(torch.randn(2, 20, 16))
            loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), torch.zeros(2, 20, dtype=torch.long))
            loss.backward()
            optimizer.step()
            changed = [k for k, v in self.tail.state_dict().items() if not torch.equal(v, before[k])]
            self.assertTrue(any(k.startswith('classifier.') for k in changed))
            self.assertEqual(any(k.startswith('layers.') for k in changed), encoder)
            self.assertFalse(self.tail.training)
        for key, value in self.model.state_dict().items():
            torch.testing.assert_close(value, author_before[key], atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
