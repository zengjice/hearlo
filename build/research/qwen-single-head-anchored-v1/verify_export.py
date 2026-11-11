"""Verify the single ONNX head on native meeting and fixed Dev prefixes."""
import argparse
import time
import numpy as np
import onnx
import onnxruntime as ort
import common as c


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('model'); args = parser.parse_args()
    from pathlib import Path
    folder = Path(args.model)
    assert c.read(c.HERE / 'train-evaluation.json')['passed'] and c.read(c.HERE / 'dev-evaluation.json')['passed']
    metadata = c.read(folder / 'qwen-model.json')
    assert metadata['head_source_sha256'] == c.sha(c.HERE / 'model.npz')
    assert metadata['deployed_action_head_parameters'] == 143048 and 'original_guard_head_sha256' not in metadata
    graph = onnx.load(folder / 'qwen-head.onnx'); onnx.checker.check_model(graph)
    assert not any(node.op_type == 'Min' for node in graph.graph.node)
    parameters = sum(int(np.prod(value.dims)) for value in graph.graph.initializer)
    assert parameters == 143048, parameters
    options = ort.SessionOptions(); options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(folder / 'qwen-head.onnx'), options, providers=['CPUExecutionProvider'])
    keys = ['meeting', *c.read(c.PREVIOUS / 'dev-sources.json')['rows']]
    summaries, times = [], []
    for key in keys:
        cache = c.engine.Cache(key)
        path = c.HERE / ('train-logits/meeting.npz' if key == 'meeting' else 'dev-logits/' + key[4:] + '.npz')
        expected = np.load(path)['logits']; actual = np.empty_like(expected)
        ends = np.r_[cache.calls[1:], len(cache.rows)]
        for i, (first, last) in enumerate(zip(cache.calls, ends, strict=True)):
            x = cache.batch([i]).numpy()[:, :, :int(cache.meta[i, 3])].copy()
            started = time.perf_counter_ns()
            output = session.run(None, {'features': x})[0].reshape(-1, 2)
            times.append((time.perf_counter_ns() - started) / 1e6)
            actual[first:last] = output[cache.rows[first:last, 6:9].astype(int)]
        error = float(np.max(np.abs(actual - expected)))
        assert error < 1e-3, (key, error)
        assert np.array_equal(c.engine.probabilities(actual) >= c.THRESHOLD,
                              c.engine.probabilities(expected) >= c.THRESHOLD), key
        summaries.append({'id': key, 'calls': len(cache.calls), 'rows': len(cache.rows), 'max_logit_error': error})
        print(key, 'single-head parity passed', flush=True)
    c.save('export-verification.json', {'passed': True, 'contexts': len(keys), 'rows': summaries,
        'deployed_parameter_count': parameters, 'original_head_veto': False,
        'head_cpu_ms': dict(zip(('p50', 'p95', 'max'), (float(np.percentile(times, 50)), float(np.percentile(times, 95)), float(max(times))))),
        'full_pipeline_latency': False, 'head_sha256': c.sha(folder / 'qwen-head.onnx')})


if __name__ == '__main__': main()
