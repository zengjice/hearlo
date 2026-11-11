"""Joint labels with training-only background retention; deploy one independent head."""
import math
import os
import resource
import time
import numpy as np
import torch
from torch.nn import functional as F
import common as c


def main():
    config = c.read(c.HERE / 'training-protocol.json')
    for path, digest in config['sources'].items(): assert c.sha(c.ROOT / path) == digest
    inputs = c.read(c.HERE / 'inputs.json'); prior = inputs['prior_supervised_inputs']
    for key in ['features', 'labels']: assert c.sha(prior[key]) == prior[key + '_sha256']
    for row in inputs['new_files'].values(): assert c.sha(row['path']) == row['sha256']
    assert c.sha(c.engine.ORIGINAL) == config['initial_head_sha256']
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True); torch.manual_seed(config['seed'])
    rng = np.random.default_rng(config['seed']); head = c.engine.model()
    original = {k: v.detach().clone() for k, v in head.state_dict().items()}
    features = np.load(prior['features'], mmap_mode='r')
    with np.load(prior['labels']) as z: saved = {k: z[k] for k in z.files}
    def load(name): return np.load(inputs['new_files'][name]['path'], mmap_mode='r')
    anchor_x, anchor_y = load('anchor-features.npy'), load('anchor-targets.npy')
    zero_x, zero_y = load('zero-features.npy'), load('zero-labels.npy')
    offset = math.log(c.THRESHOLD / (1-c.THRESHOLD))
    optimizer = torch.optim.AdamW([p for p in head.parameters() if p.requires_grad],
        lr=config['learning_rate'], weight_decay=config['weight_decay'], foreach=False)
    def margin(values):
        out = head(torch.from_numpy(values))['action'].reshape(len(values), -1, 2)
        return out[..., 1] - out[..., 0] - offset
    c.save('training-started.json', {'pid': os.getpid(), 'automatic_restart': False, 'steps': config['steps']})
    started = time.monotonic(); head.train()
    exposure = np.zeros(len(features), np.int64)
    with (c.HERE / 'training.jsonl').open('x', buffering=1) as log:
        for step in range(config['steps']):
            assert time.monotonic()-started < 600 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss < 3*1024**3
            selected = []
            for domain in ['old', 'meeting']:
                for kind in ['positive', 'negative']:
                    pool = saved[domain+'_'+kind]; hard = saved[domain+'_hard_'+kind]
                    selected.extend(rng.choice(pool, 4)); selected.extend(rng.choice(hard if len(hard) else pool, 4))
            selected = np.asarray(selected); np.add.at(exposure, selected, 1)
            truth = torch.from_numpy(saved['labels'][selected])
            values = margin(np.array(features[selected], copy=True))
            supervised = F.softplus(-values[truth == 1]).mean() + 2*F.softplus(values[truth == 0]).mean()
            anchors = rng.integers(len(anchor_x), size=config['additional_anchor_batch'])
            teacher = torch.from_numpy(np.array(anchor_y[anchors], copy=True)); valid = torch.isfinite(teacher)
            anchor_margin = margin(np.array(anchor_x[anchors], copy=True))
            retention = F.binary_cross_entropy_with_logits(anchor_margin[valid], torch.sigmoid(teacher[valid]-offset))
            silence = rng.integers(len(zero_x), size=config['additional_zero_batch'])
            silence_margin = margin(np.array(zero_x[silence], copy=True))
            silence_mask = torch.from_numpy(np.array(zero_y[silence], copy=True)) == 0
            silence_loss = F.softplus(silence_margin[silence_mask]).mean()
            loss = supervised + config['anchor_loss_weight']*retention + config['zero_loss_weight']*silence_loss
            assert torch.isfinite(loss)
            if step == 0:
                # At initialization the teacher is the same head: retention has zero target residual.
                assert float((anchor_margin[valid]-(teacher[valid]-offset)).detach().abs().max()) < 1e-3
            optimizer.zero_grad(); loss.backward()
            norm = torch.nn.utils.clip_grad_norm_([p for p in head.parameters() if p.requires_grad], config['clip_norm'])
            assert torch.isfinite(norm); optimizer.step()
            if step == 0 or (step+1) % 100 == 0:
                row = {'step': step+1, 'supervised': float(supervised.detach()), 'retention': float(retention.detach()),
                       'silence': float(silence_loss.detach()), 'seconds': time.monotonic()-started}
                log.write(c.json.dumps(row)+'\n'); print(row, flush=True)
    for k in ['pool.weight', 'pool.bias']: assert torch.equal(head.state_dict()[k], original[k])
    assert any(not torch.equal(v, original[k]) for k, v in head.state_dict().items())
    with (c.HERE / 'model.npz').open('xb') as stream:
        np.savez_compressed(stream, **{k: v.detach().numpy() for k, v in head.state_dict().items()})
    np.savez_compressed(c.HERE / 'training-exposure.npz', counts=exposure)
    c.save('training-result.json', {'completed': True, 'steps': config['steps'], 'seconds': time.monotonic()-started,
        'model_sha256': c.sha(c.HERE / 'model.npz'), 'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'initial_teacher_residual_checked': True, 'pool_unchanged': True, 'deployed_action_heads': 1,
        'old_head_veto': False, 'quality_evaluated': False, 'product_changed': False,
        'unknowns_used_as_human_labels': False, 'Dev_used_for_training': False})


if __name__ == '__main__': main()
