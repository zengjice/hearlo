"""Full-batch optimization of the identifiable binary part of a native linear head."""
import torch
from torch import nn
from torch.nn import functional as F

from native_stream_head import NativeStreamHead


def binary_model(state):
    weights = state['classifier.weight'].reshape(8, 2, -1).double()
    bias = state['classifier.bias'].reshape(8, 2).double()
    model = nn.Linear(weights.shape[-1], 8, dtype=torch.float64)
    with torch.no_grad():
        model.weight.copy_(weights[:, 1] - weights[:, 0])
        model.bias.copy_(bias[:, 1] - bias[:, 0])
    return model


def masked_loss(logits, targets):
    valid = targets != -100
    count = valid.sum()
    if not count:
        raise ValueError('The objective requires labeled subframes')
    return F.binary_cross_entropy_with_logits(logits, targets.clamp_min(0).to(logits.dtype),
        weight=valid.to(logits.dtype), reduction='sum') / count


def optimize(model, features, targets, config, progress=None):
    optimizer = torch.optim.LBFGS(model.parameters(), **config)
    history = []

    def evaluate():
        optimizer.zero_grad(set_to_none=True)
        loss = masked_loss(model(features), targets)
        loss.backward()
        gradients = torch.cat([p.grad.reshape(-1) for p in model.parameters()])
        if not torch.isfinite(loss) or not torch.isfinite(gradients).all():
            raise ValueError('Nonfinite full-batch objective or gradient')
        return loss, float(gradients.abs().max())

    def closure():
        loss, gradient = evaluate()
        row = {'evaluation': len(history) + 1, 'training_loss': float(loss.detach()),
               'gradient_max_absolute': gradient}
        history.append(row)
        if progress is not None:
            progress(row)
        return loss

    optimizer.step(closure)
    final_loss, gradient = evaluate()
    state = optimizer.state[next(model.parameters())]
    if state['func_evals'] != len(history):
        raise ValueError('Optimizer evaluation accounting differs from the trace')
    return {'history': history, 'iterations': state['n_iter'], 'function_evaluations': state['func_evals'],
            'final_training_loss': float(final_loss.detach()), 'final_gradient_max_absolute': gradient,
            'gradient_tolerance_met': gradient <= config['tolerance_grad'],
            'scope': 'Numerical stopping diagnostics for unregularized full-batch cross entropy; not a generalization or quality guarantee.'}


def export_head(model, mean, std):
    head = NativeStreamHead(mean, std, 'linear')
    with torch.no_grad():
        head.classifier.weight.copy_(torch.stack((-model.weight / 2, model.weight / 2), dim=1).reshape(16, -1).float())
        head.classifier.bias.copy_(torch.stack((-model.bias / 2, model.bias / 2), dim=1).reshape(16).float())
    return head.eval()
