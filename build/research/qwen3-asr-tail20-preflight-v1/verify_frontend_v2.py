"""Prove the minimal audio frontend matches all actual F0 tensors, without a model."""
from pathlib import Path
from transformers.models.qwen3_asr.feature_extraction_qwen3_asr import Qwen3ASRFeatureExtractor
import probe as p
import contract as c
from audio_frontend import extract


def main():
    plan = p.check(); forward = p.read(p.HERE / 'forward.json')
    files = [Path(__file__), p.HERE / 'audio_frontend.py', p.HERE / 'protocol.json', p.HERE / 'forward.json',
        p.ASSETS / 'processor_config.json', p.HERE / 'frontend-verification-process.json', p.HERE / 'frontend-verification.log']
    bound = {str(file): p.sha(file) for file in files}
    p.save(p.HERE / 'frontend-protocol.json', {'source_sha256': bound,
        'scope': 'Direct official feature-extractor call with the original processor audio defaults. Comparebothconsumedtensorsagainstall267streamand3CPUreferenceinputhashes,not just shape. No tokenizer,model,head,training,downloadorupload;preprocessingonly. Failure stops minimal-frontend admission.',
        'new_model_calls': 0, 'optimizer_updates': 0})
    extractor = Qwen3ASRFeatureExtractor.from_dict(p.read(p.ASSETS / 'processor_config.json')['feature_extractor'])
    assert extractor.dither == 0
    comparisons = []
    def check(raw, expected, identity):
        actual = extract(raw, extractor)
        assert set(actual) == {'input_features', 'input_features_mask'}
        for name, value in actual.items():
            assert {'shape': list(value.shape), 'sha256': p.digest(value.numpy())} == expected[name], (identity, name)
        comparisons.append(identity)
    for job in plan['cpu_reference_jobs']:
        record = next(r for r in forward['records'] if r.get('phase') == 'reference' and r['device'] == 'cpu' and r['id'] == job['id'])
        check(p.pcm(job['path'])[job['start']:job['end']], record['inputs'], 'reference-' + job['id'])
    for job in plan['stream_jobs']:
        raw = p.pcm(job['path'])
        for record in forward['stream'][job['id']]:
            check(c.slice_pcm(raw, record['end']), record['inputs'], job['id'] + ':' + str(record['end']))
    assert len(comparisons) == 270
    for file, expected in bound.items():
        assert p.sha(file) == expected, file
    p.save(p.HERE / 'frontend-verification.json', {'passed': True, 'exact_audio_input_pairs': len(comparisons),
        'tensor_hashes_exact': 540, 'identities': comparisons, 'new_model_calls': 0, 'new_head_calls': 0,
        'optimizer_updates': 0, 'quality_accepted': False, 'source_sha256': {**bound,
            str(p.HERE / 'frontend-protocol.json'): p.sha(p.HERE / 'frontend-protocol.json')}})
    print({'minimal_frontend_verified': True, 'exact_audio_input_pairs': 270, 'tensor_hashes': 540, 'new_model_calls': 0}, flush=True)


if __name__ == '__main__':
    main()
