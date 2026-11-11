"""Export the fixed MFCC/LDA/GRU checkpoint as one stateful CPU graph."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import torch
from torch import nn


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Step(nn.Module):
    def __init__(self, state, lda, embedding):
        super().__init__()
        self.register_buffer('input_mean', torch.from_numpy(state['input_mean']))
        self.register_buffer('input_std', torch.from_numpy(state['input_std']))
        self.register_buffer('lda', torch.from_numpy(lda.astype(np.float64)))
        self.register_buffer('embedding', torch.from_numpy(embedding.astype(np.float64)))
        self.gru = nn.GRU(77, 32, batch_first=True)
        self.readout = nn.Linear(32, 6)
        weights = {k: torch.from_numpy(v) for k, v in state.items()}
        self.load_state_dict({**self.state_dict(), **weights}, strict=True)

    def forward(self, window, mean, hidden):
        projected = (window.double()-mean[:, None]).flatten(1) @ self.lda.T
        # Preserve the research frontend's explicit rounding after LDA.
        projected = projected.float().double()
        projected = projected-projected.mean(dim=1, keepdim=True)
        norm = torch.sqrt(torch.sum(projected*projected, dim=1, keepdim=True))
        projected = projected/torch.where(norm > 0, norm, torch.ones_like(norm))
        raw = torch.cat(((projected @ self.embedding.T).float(), window[:, 3]), dim=1)
        features = ((raw-self.input_mean)/self.input_std)[:, None]
        states, last = self.gru(features, hidden)
        return self.readout(states), last


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--lda', type=Path, required=True)
    parser.add_argument('--embedding', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.checkpoint) as z:
        state = {k: z[k].copy() for k in z.files}
    body = args.lda.read_bytes()
    assert len(body) == 16815
    lda = np.frombuffer(body[15:], '<f4').reshape(40, 105)
    lda = lda[:, [15*t+c for t in range(7) for c in range(13)]].copy()
    embedding = np.load(args.embedding)
    assert embedding.shape == (64, 40)
    model = Step(state, lda, embedding).eval()
    args.output.mkdir(parents=True, exist_ok=False)
    destination = args.output/'filler.onnx'
    inputs = (torch.zeros(1, 7, 13), torch.zeros(1, 13, dtype=torch.float64),
              torch.zeros(1, 1, 32))
    with torch.inference_mode():
        torch.onnx.export(model, inputs, str(destination), opset_version=17,
                          input_names=['window', 'mean', 'hidden'],
                          output_names=['logits', 'next_hidden'], dynamo=False)
    onnx.checker.check_model(onnx.load(destination))
    metadata = {
        'kind': 'mfa-linear', 'schema_version': 1, 'sample_rate': 16000,
        'threshold': 0.9872376885394987, 'confirmation_frames': 6,
        'input': '13MFCC, causal prefix mean, seven-frame LDA40, orthogonal64, raw13',
        'hidden': 32, 'checkpoint_sha256': sha(args.checkpoint),
        'onnx_sha256': sha(destination),
        'source_sha256': {str(p): sha(p) for p in [args.checkpoint, args.lda, args.embedding]},
        'quality_accepted': False, 'known_limitations': [
            'Normal speech including 然后 can be attenuated; short fillers may be missed.',
            'No independent hourly-risk or English-mix qualification.'],
        'attribution': 'LDA adapted from MontrealCorpusTools/mandarin_mfa '
            'cfbee14002d514fcf411c16676877a96b7afe6ff, CC BY 4.0; '
            'task head trained by Hearlo using reviewed AliMeeting excerpts.',
    }
    (args.output/'model.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+'\n')
    (args.output/'MODEL_NOTICES.txt').write_text(
        'LDA projection: Montreal Corpus Tools, Mandarin MFA model, CC BY 4.0.\n'
        'https://huggingface.co/MontrealCorpusTools/mandarin_mfa/tree/'
        'cfbee14002d514fcf411c16676877a96b7afe6ff\n'
        'https://creativecommons.org/licenses/by/4.0/\n'
        'Modified: pitch inputs removed; causal prefix normalization and action head added.\n'
        'Training audio attribution: Alibaba Group, AliMeeting, CC BY-SA 4.0.\n'
        'https://www.openslr.org/119/\n'
        'No corpus audio is included in this model bundle.\n')
    print(json.dumps({'exported': str(destination), 'bytes': destination.stat().st_size,
                      'checkpoint_sha256': metadata['checkpoint_sha256'], 'training_updates': 0}))


if __name__ == '__main__':
    main()
