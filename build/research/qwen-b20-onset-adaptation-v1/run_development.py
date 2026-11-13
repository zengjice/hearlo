"""One fixed regression screen after listening; preserves the failed original gate."""
import shutil
import time
from datetime import datetime, timezone

import torch
import common as c
import evaluate


def main():
    # Bind the actual saved submission; no synthesized listening answers.
    feedbacks = list((c.HERE / 'full-feedback').glob('*.json'))
    assert len(feedbacks) == 1, 'Choose and bind a submission explicitly if feedback changes'
    feedback_path = feedbacks[0]
    feedback = c.read(feedback_path)
    assert c.sha(feedback_path) == feedback_path.stem
    manifest = c.read(c.HERE / 'full-listening.json')
    assert c.sha(c.HERE / 'full-listening.json') == feedback['package_sha256']
    assert c.sha(c.HERE / 'model.npz') == feedback['model_sha256'] == manifest['model_sha256']
    assert feedback['listened'] and feedback['filler'] == 'less' and feedback['normal_content'] == 'no'
    assert feedback['source_zip_sha256'] == manifest['source_zip_sha256']
    for key, value in manifest['audio'].items():
        assert c.sha(c.ROOT / value['path']) == value['sha256'] == feedback['audio_sha256'][key]
    protocol = c.read(c.HERE / 'training-protocol.json')
    for path, digest in protocol['sources'].items():
        assert c.sha(c.ROOT / path) == digest, path
    original = c.read(c.HERE / 'train-evaluation.json')
    assert not original['passed']
    assert [k for k, value in original['checks'].items() if not value] == ['boundary_growth_limited']
    decision = {
        'schema': 'hearlo-post-listening-regression-decision-v1',
        'recorded_at': datetime.now(timezone.utc).isoformat(),
        'feedback_sha256': c.sha(feedback_path),
        'model_sha256': c.sha(c.HERE / 'model.npz'),
        'original_training_protocol_sha256': c.sha(c.HERE / 'training-protocol.json'),
        'original_train_evaluation_sha256': c.sha(c.HERE / 'train-evaluation.json'),
        'original_gate_passed': False,
        'reason': 'User reports fewer residuals, no noticed normal-word damage and natural overall transitions; still misses and occasional artifacts. Existing MVP authorization allows a fixed rejection screen, not automatic release.',
        'posthoc_continuation': True,
        'scope': 'One evaluation of the frozen head on the existing exposed 50 Dev contexts; no fitting, model selection or threshold search.',
        'stop_conditions': ['Any lost baseline half-covered target', 'Any added known KEEP or protected-normal contact', 'Any synthetic-zero hit'],
        'pass_action': 'Eligible for isolated export/parity and deployment timing checks only; original gate remains failed and listening issues remain open.',
        'fail_action': 'Stop promotion; keep current Build21 and analyze the concrete regression without automatic retraining.',
        'full_recording_listened_assumed': False,
        'independent_blind_evaluation': False,
        'quality_accepted': False,
        'product_changed': False,
    }
    c.save('post-listening-decision.json', decision)
    evidence = c.NEW / 'evidence/onset-adaptation-v1'
    for source in [feedback_path, c.HERE / 'full-listening.json', c.HERE / 'post-listening-decision.json']:
        destination = evidence / source.name
        assert not destination.exists()
        shutil.copyfile(source, destination)
        assert c.sha(source) == c.sha(destination)
    torch.set_num_threads(1)
    output = c.HERE / 'post-listening-dev-logits'
    output.mkdir(exist_ok=False)
    started = time.perf_counter()
    result = evaluate.old_contexts(c.engine.model(c.HERE / 'model.npz'), 'dev', output)
    result.update(model_sha256=decision['model_sha256'],
                  continuation_decision_sha256=c.sha(c.HERE / 'post-listening-decision.json'),
                  elapsed_sec=time.perf_counter() - started,
                  original_training_gate_passed=False, independent_blind_evaluation=False,
                  fitting=False, product_changed=False)
    assert c.sha(c.HERE / 'model.npz') == decision['model_sha256']
    c.save('post-listening-dev-evaluation.json', result)
    print({k: v for k, v in result.items() if k != 'rows'}, flush=True)


if __name__ == '__main__':
    main()
