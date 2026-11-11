"""The unchanged last Conformer blocks and classifier, for offline adaptation."""

import torch
from transformers.models.wav2vec2_bert.modeling_wav2vec2_bert import Wav2Vec2BertEncoderLayer


class FilledPauseTail(torch.nn.Module):
    def __init__(self, config, layer_count=2):
        super().__init__()
        if config.position_embeddings_type != 'relative_key' or config.add_adapter or config.use_weighted_layer_sum:
            raise ValueError('Tail extraction requires relative-key layers without adapters or weighted sums')
        if not 0 < layer_count <= config.num_hidden_layers:
            raise ValueError('Tail layer count is outside the encoder')
        self.layers = torch.nn.ModuleList(Wav2Vec2BertEncoderLayer(config) for _ in range(layer_count))
        self.classifier = torch.nn.Linear(config.hidden_size, config.num_labels)

    def forward(self, hidden):
        # Cached windows contain all context positions and have no padded feature tokens.
        for layer in self.layers:
            hidden = layer(hidden)
        return self.classifier(hidden)

    def copy_from_author(self, model):
        for target, source in zip(self.layers, model.wav2vec2_bert.encoder.layers[-len(self.layers):]):
            target.load_state_dict(source.state_dict(), strict=True)
        self.classifier.load_state_dict(model.classifier.state_dict(), strict=True)

    def enable_adaptation(self, encoder):
        self.requires_grad_(False)
        self.layers.requires_grad_(encoder)
        self.classifier.requires_grad_(True)
        # Both controlled arms disable dropout/LayerDrop; eval still allows gradients.
        self.eval()
