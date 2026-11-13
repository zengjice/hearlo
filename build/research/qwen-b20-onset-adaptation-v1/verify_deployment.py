"""Verify this fixed single-head export on previously evaluated real prefixes."""
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import common as c

MODEL = Path('/Volumes/Inbox/Hearlo/models/qwen-b20-onset-adapt-v1')


def main():
    assert c.read(c.HERE / 'post-listening-dev-evaluation.json')['passed']
    metadata = c.read(MODEL / 'qwen-model.json')
    assert metadata['head_source_sha256'] == c.sha(c.HERE / 'model.npz')
    assert metadata['deployed_action_head_parameters'] == 143048
    assert 'original_guard_head_sha256' not in metadata
    graph = onnx.load(MODEL / 'qwen-head.onnx')
    onnx.checker.check_model(graph)
    parameters = sum(int(np.prod(value.dims)) for value in graph.graph.initializer)
    assert parameters == 143048 and not any(node.op_type == 'Min' for node in graph.graph.node)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(MODEL / 'qwen-head.onnx'), options, providers=['CPUExecutionProvider'])
    entries = c.read(c.ROOT / 'datasets/2026-11-10-v1/manifests/qwen-exposed-dev.json')['contexts']
    jobs = [(str(r['id']), c.HERE.parent / f"meeting-primary-adaptation-v1/native/dev-{r['id']}",
             c.HERE / f"post-listening-dev-logits/{r['id']}.npz") for r in entries]
    jobs += [('meeting', c.HERE.parent / 'meeting-primary-adaptation-v1/native/meeting', c.HERE / 'train-logits/meeting.npz'),
             ('b20', c.OUT / 'native/b20', c.HERE / 'b20-logits.npz')]
    summaries, times = [], []
    for key, path, logits in jobs:
        cache = c.engine.Cache(path)
        expected = np.load(logits)['logits']
        actual = np.empty_like(expected)
        ends = np.r_[cache.calls[1:], len(cache.rows)]
        for i, (first, last) in enumerate(zip(cache.calls, ends, strict=True)):
            x = cache.batch([i]).numpy()[:, :, :int(cache.meta[i, 3])].copy()
            started = time.perf_counter_ns()
            output = session.run(None, {'features': x})[0].reshape(-1, 2)
            times.append((time.perf_counter_ns() - started) / 1e6)
            actual[first:last] = output[cache.rows[first:last, 6:9].astype(int)]
        error = float(np.max(np.abs(actual - expected)))
        assert error < 1e-3, (key, error)
        assert np.array_equal(c.probabilities(actual) >= c.THRESHOLD, c.probabilities(expected) >= c.THRESHOLD), key
        assert np.array_equal(c.accepted(cache, actual), c.accepted(cache, expected)), key
        summaries.append({'id': key, 'calls': len(cache.calls), 'rows': len(cache.rows), 'max_logit_error': error})
    result = {'passed': True, 'contexts': len(jobs), 'rows': summaries,
        'queries': sum(r['rows'] for r in summaries), 'deployed_parameter_count': parameters,
        'original_head_veto': False, 'ordered_policy_decisions_exact': True,
        'head_cpu_ms': {name: float(np.percentile(times, q)) for name, q in [('p50', 50), ('p95', 95), ('max', 100)]},
        'full_pipeline_latency': False, 'head_sha256': c.sha(MODEL / 'qwen-head.onnx'),
        'original_training_gate_passed': False, 'quality_accepted': False, 'product_changed': False}
    c.save('export-verification.json', result)
    print({k: v for k, v in result.items() if k != 'rows'}, flush=True)


if __name__ == '__main__':
    main()
