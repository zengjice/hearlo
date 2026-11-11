"""Untrained sequence head and the same strict official audio-only model subset."""
from pathlib import Path
import gc
import hashlib
import importlib.util
import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.qwen3_asr import modeling_qwen3_asr as native

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'local-cnn-tcn-preflight-v1/model.py'
spec = importlib.util.spec_from_file_location('original_blocks_for_qwen_tail20', SOURCE)
blocks = importlib.util.module_from_spec(spec); spec.loader.exec_module(blocks)


def fingerprint(model):
    return {key: hashlib.sha256(value.detach().cpu().numpy().tobytes()).hexdigest() for key, value in model.state_dict().items()}


class TailHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_norm = nn.LayerNorm(1024)
        self.project = nn.Linear(1024, 64)
        self.blocks = nn.ModuleList([blocks.CausalBlock(d) for d in (1, 2, 4)])
        self.action = nn.Linear(64, 8)
        self.pool = nn.Linear(64, 12)

    def forward(self, features):
        x = F.gelu(self.project(self.input_norm(features.transpose(1, 2)))).transpose(1, 2)
        for block in self.blocks:
            x = block(x)
        x = x.transpose(1, 2)
        return {'action': self.action(x).reshape(x.shape[0], x.shape[1], 4, 2),
                'pool': self.pool(x).reshape(x.shape[0], x.shape[1], 4, 3)}


def pack(sequence, last_real_index):
    if sequence.ndim != 2 or sequence.shape[1] != 1024 or not 0 <= last_real_index < len(sequence) or last_real_index >= 26:
        raise ValueError('Invalid real Qwen sequence')
    return F.pad(sequence[:last_real_index + 1].T.unsqueeze(0), (26 - last_real_index - 1, 0))


class AudioOnly(nn.Module):
    def __init__(self, config):
        super().__init__(); self.config = config
        self.audio_tower = native.Qwen3ASREncoder._from_config(config.audio_config, attn_implementation='sdpa')
        self.multi_modal_projector = native.Qwen3ASRMultiModalProjector(config)

    def forward(self, inputs):
        return native.Qwen3ASRModel.get_audio_features(self, inputs['input_features'], inputs['input_features_mask'], return_dict=True).pooler_output


def load_audio(assets):
    config = AutoConfig.from_pretrained(assets, local_files_only=True)
    model = AudioOnly(config).eval().requires_grad_(False)
    with safe_open(Path(assets) / 'model.safetensors', framework='pt', device='cpu') as source:
        keys = [key for key in source.keys() if key.startswith(('model.audio_tower.', 'model.multi_modal_projector.'))]
        assert len(keys) == 301 and set(keys) == {'model.' + key for key in model.state_dict()}
        state = {key[len('model.'):]: source.get_tensor(key).float() for key in keys}
    model.load_state_dict(state, strict=True)
    for key, value in model.state_dict().items():
        assert torch.equal(value, state[key])
    assert sum(p.numel() for p in model.parameters()) == 186376192
    before = fingerprint(model)
    del state; gc.collect()
    assert not hasattr(model, 'language_model') and not hasattr(model, 'lm_head') and not hasattr(model, 'generate')
    return model, before
