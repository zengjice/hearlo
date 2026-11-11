"""One independently deployable action head, supervised by old and new labels."""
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
    for relative, digest in config['sources'].items(): assert c.sha(c.ROOT / relative) == digest
    inputs = c.read(c.HERE / 'supervised-inputs.json')
    assert inputs['passed'] and inputs['no_dev_inputs']
    assert c.sha(inputs['features']) == inputs['features_sha256']
    assert c.sha(inputs['labels']) == inputs['labels_sha256']
    assert c.sha(c.engine.ORIGINAL) == config['initial_head_sha256']
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(config['seed']); rng = np.random.default_rng(config['seed'])
    head = c.engine.model()
    original = {name: value.detach().clone() for name, value in head.state_dict().items()}
    features = np.load(inputs['features'], mmap_mode='r')
    with np.load(inputs['labels']) as z: saved = {key: z[key] for key in z.files}
    truth = saved['labels']; offset = math.log(c.THRESHOLD / (1-c.THRESHOLD))
    optimizer = torch.optim.AdamW([p for p in head.parameters() if p.requires_grad],
        lr=config['learning_rate'], weight_decay=config['weight_decay'], foreach=False)
    c.save('training-started.json', {'pid': os.getpid(), 'steps': config['steps'], 'automatic_restart': False})
    first_loss = None; exposure = np.zeros(len(features), np.int64)
    started = time.monotonic(); head.train()
    with (c.HERE / 'training.jsonl').open('x', buffering=1) as log:
        for step in range(config['steps']):
            assert time.monotonic()-started < 600 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss < 3*1024**3
            chosen = []
            for domain in ['old', 'meeting']:
                for kind in ['positive', 'negative']:
                    uniform = saved[domain+'_'+kind]; hard = saved[domain+'_hard_'+kind]
                    chosen.extend(rng.choice(uniform, 4))
                    chosen.extend(rng.choice(hard if len(hard) else uniform, 4))
            chosen = np.asarray(chosen, np.int64)
            np.add.at(exposure, chosen, 1)
            x = torch.from_numpy(np.array(features[chosen], copy=True))
            y = torch.from_numpy(truth[chosen])
            output = head(x)['action'].reshape(len(chosen), -1, 2)
            margin = output[..., 1] - output[..., 0] - offset
            positive = F.softplus(-margin[y == 1]).mean()
            negative = F.softplus(margin[y == 0]).mean()
            loss = positive + 2*negative
            assert torch.isfinite(loss)
            if step == 0:
                m = margin.detach().numpy(); t = y.numpy()
                expected = float(np.logaddexp(0, -m[t == 1]).mean() + 2*np.logaddexp(0, m[t == 0]).mean())
                assert abs(float(loss.detach())-expected) < 1e-5
                first_loss = float(loss.detach())
            optimizer.zero_grad(); loss.backward()
            norm = torch.nn.utils.clip_grad_norm_([p for p in head.parameters() if p.requires_grad], config['clip_norm'])
            assert torch.isfinite(norm); optimizer.step()
            if step == 0 or (step+1) % 100 == 0:
                row = {'step': step+1, 'loss': float(loss.detach()), 'positive': float(positive.detach()),
                       'negative': float(negative.detach()), 'seconds': time.monotonic()-started}
                log.write(c.json.dumps(row)+'\n'); print(row, flush=True)
    for key in ['pool.weight', 'pool.bias']: assert torch.equal(head.state_dict()[key], original[key])
    assert any(not torch.equal(value, original[key]) for key, value in head.state_dict().items())
    with (c.HERE / 'model.npz').open('xb') as stream:
        np.savez_compressed(stream, **{key: value.detach().numpy() for key, value in head.state_dict().items()})
    np.savez_compressed(c.HERE / 'training-exposure.npz', counts=exposure)
    c.save('training-result.json', {'completed': True, 'steps': config['steps'], 'seconds': time.monotonic()-started,
        'model_sha256': c.sha(c.HERE / 'model.npz'), 'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'first_loss_independently_checked': True, 'first_loss': first_loss, 'pool_unchanged': True,
        'deployed_action_heads': 1, 'old_head_veto': False, 'quality_evaluated': False, 'product_changed': False,
        'sample_draws': int(exposure.sum()), 'unseen_supervised_calls': int((exposure == 0).sum())})


if __name__ == '__main__': main()
