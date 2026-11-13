"""Run one isolated signed GPU/XPC replay; never modify the delivered app."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import common as c

MODEL = Path('/Volumes/Inbox/Hearlo/models/qwen-b20-onset-adapt-v1')


def main():
    assert c.read(c.HERE / 'export-verification.json')['passed']
    signed = c.read(c.ROOT / 'build/reports/continuous-mute-build21-v1/signed.json')
    identity = signed['identity']
    assert identity in subprocess.check_output(['security', 'find-identity', '-v', '-p', 'codesigning'], text=True)
    previous = Path(signed['probe'])
    probe = c.OUT / 'native-deployment/HearloPlaybackReplay.app'
    original_head = c.sha(previous / 'Contents/XPCServices/HearloDetector.xpc/Contents/Resources/qwen-head.onnx')
    if sys.argv[1:] == ['--verify-only']:
        verify(probe, previous, original_head)
        return
    assert not probe.exists()
    probe.parent.mkdir(exist_ok=False)
    # APFS clones keep the large, unchanged encoder out of another physical copy.
    subprocess.run(['/bin/cp', '-cR', str(previous), str(probe)], check=True)
    service = probe / 'Contents/XPCServices/HearloDetector.xpc'
    resources = service / 'Contents/Resources'
    for name in ('qwen-head.onnx', 'qwen-model.json'):
        subprocess.run(['/bin/cp', str(MODEL / name), str(resources / name)], check=True)
    for name, digest in c.read(MODEL / 'qwen-model.json')['files'].items():
        assert c.sha(resources / name) == digest
    for target in (service, probe):
        subprocess.run(['codesign', '--force', '--sign', identity, '--timestamp=none', '--options', 'runtime', str(target)], check=True)
    subprocess.run(['codesign', '--verify', '--deep', '--strict', str(probe)], check=True)
    source = c.RESEARCH / 'data/source-stereo.f32'
    assert c.sha(source) == '10850530da45c6301f087a47bf7b8e7602df859ff21e630ea38bb1158fa56b1a'
    output = probe.parent
    args = [str(probe / 'Contents/MacOS/HearloPlaybackReplay'), str(source), str(output / 'gain48.f32'),
            str(output / 'inference.json'), 'mute', 'qwen-metal', '--trace', '960']
    c.save('native-deployment-protocol.json', {'command': args, 'model_sha256': c.sha(c.HERE / 'model.npz'),
        'head_sha256': c.sha(resources / 'qwen-head.onnx'), 'team': signed['team'],
        'source_sha256': c.sha(source), 'hardware_audio_used': False, 'cloud_used': False,
        'scope': 'Cold-start source-zero engineering replay; different phase from long-stream human audition. Not a quality or physical-latency measurement.'})
    with (output / 'run.log').open('x') as log:
        subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=True)
    verify(probe, previous, original_head)


def verify(probe, previous, original_head):
    output = probe.parent
    assert original_head == '68380223b4682f211a5d279763b800f48e8e598f5df121398c9933ec6b96c0c1'
    assert c.sha(probe / 'Contents/XPCServices/HearloDetector.xpc/Contents/Resources/qwen-head.onnx') == c.read(c.HERE / 'export-verification.json')['head_sha256']
    result = c.read(output / 'inference.json')
    assert result['input_frames48'] == result['output_source_frames48'] == 5561280
    assert not result['failure'] and result['backend'] == 'ggml-metal-f32'
    assert result['requests'] == result['completed']
    assert not any(result[k] for k in ('timed_out', 'failed_requests', 'analysis_dropped48', 'analysis_skipped48', 'unmapped_spans', 'expired_spans', 'rejected_spans'))
    assert result['playback_decisions'] and all(d['gain_curve'] == 'amplitude' and d['attack_frames48'] == d['release_frames48'] == 144 and d['requested_gain'] == 0 for d in result['playback_decisions'])
    gain = np.fromfile(output / 'gain48.f32', dtype='<f4')
    assert len(gain) == 5561280 and np.isfinite(gain).all() and np.all((gain >= 0) & (gain <= 1))
    assert c.sha(previous / 'Contents/XPCServices/HearloDetector.xpc/Contents/Resources/qwen-head.onnx') == original_head
    summary = {k: result[k] for k in ('requests', 'completed', 'accepted_spans', 'expired_spans', 'rejected_spans',
        'backpressure_pauses', 'silence_pauses', 'fixed_output_delay_frames48')}
    replay = c.module('onset_deployment_gain', c.ROOT / 'build/reports/continuous-mute-build21-v1/verify_gain.py')
    expected, mask = replay.replay(replay.library('gravtice-continuous-mute-b21'), result['playback_decisions'], len(gain))
    assert np.array_equal(gain, expected) and np.all(gain[~mask] == 1)
    timing = np.array([row['round_trip_us'] / 1000 for row in result['reply_timings']])
    summary.update(request_round_trip_p95_ms=float(np.percentile(timing, 95)), fixed_arrival_gain_exact=True,
                   outside_accepted_interval_changes=0)
    summary.update(passed=True, source_buffer_ms=100, physical_latency_measured=False, product_changed=False,
                   model_sha256=c.sha(c.HERE / 'model.npz'), original_training_gate_passed=False)
    c.save('native-deployment-verification.json', summary)
    print(summary, flush=True)


if __name__ == '__main__':
    main()
