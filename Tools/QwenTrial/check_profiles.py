"""Check the release lock against native preset functions and optional local models."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts', action='store_true', help='Require local model files and verify their SHA256; no downloads')
    args = parser.parse_args()
    registry = json.loads((ROOT / 'config/processing-profiles.json').read_text())
    profiles = registry['profiles']
    delivered = profiles[registry['delivered_profile']]
    check(delivered['status'] == 'delivered_trial', 'Delivered pointer must select a delivered profile')
    check(profiles[registry['current_audition_profile']]['status'] == 'listening_prototype', 'Audition pointer must select a prototype')
    build = re.search(r'set\(HEARLO_BUILD_NUMBER (\d+)\)', (ROOT / 'CMakeLists.txt').read_text())
    check(build and int(build[1]) == delivered['build_number'], 'Build number and delivered profile differ')
    for path, expected in registry['delivered_source_sha256'].items():
        check(sha(ROOT / path) == expected, f'Runtime source changed: {path}; review and update the profile lock')
    # Call the actual C++ functions. No ONNX, GPU, audio device or model load.
    source = r'''#include "Shared/ProcessingStrength.hpp"
#include "Detector/Qwen/QwenConfirmation.hpp"
#include <iomanip>
#include <iostream>
int main() {
    using namespace hearlo;
    const auto gentle=processingGain(ProcessingStrength::gentle);
    const auto strong=processingGain(ProcessingStrength::strong);
    const auto mute=processingGain(ProcessingStrength::mute);
    std::cout<<std::setprecision(17)<<QwenConfirmation::acceptancePoint<<' '
        <<gentle<<' '<<strong<<' '<<mute<<' '
        <<processingAttackFrames(mute)<<' '<<processingReleaseFrames(true,mute)<<' '
        <<processingReleaseFrames(false,gentle)<<' '<<processingReleaseFrames(true,strong)<<' '
        <<processingUsesDecibelFade(true,strong)<<' '<<processingUsesDecibelFade(false,strong)<<' '
        <<processingUsesDecibelFade(true,mute)<<'\n';
}
'''
    with tempfile.TemporaryDirectory(prefix='hearlo-profile-') as folder:
        folder = Path(folder)
        (folder / 'probe.cpp').write_text(source)
        subprocess.run(['xcrun', 'clang++', '-std=c++17', '-Wall', '-Wextra', '-Werror', '-I', str(ROOT),
                        str(folder / 'probe.cpp'), '-o', str(folder / 'probe')], check=True)
        actual = list(map(float, subprocess.check_output([str(folder / 'probe')], text=True).split()))
    presets = delivered['presets']
    expected = [delivered['qwen_threshold'], 10 ** (presets['gentle_db'] / 20), 10 ** (presets['strong_db'] / 20),
                presets['mute_gain'], presets['mute_attack_frames48'], presets['mute_release_frames48'],
                presets['default_release_frames48'], presets['qwen_strong_release_frames48'], 1, 0, 0]
    check(len(actual) == len(expected) and all(math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9)
          for a, b in zip(actual, expected)), 'Native threshold or preset differs from the delivered profile')
    verified = 0
    for name, profile in profiles.items():
        check((ROOT / profile['report']).is_file(), f'Missing report for {name}')
        check(profile['deployed_action_heads'] == len(profile['head_source_sha256']), f'Head count differs: {name}')
        if not args.artifacts:
            continue
        directory = ROOT / profile['model_directory']
        metadata = json.loads((directory / 'qwen-model.json').read_text())
        check(metadata['threshold'] == profile['qwen_threshold'], f'Model threshold differs: {name}')
        check(metadata['source_buffer_ms'] == profile['timing']['source_buffer_ms'], f'Model source buffer differs: {name}')
        check(metadata['deployed_action_head_parameters'] == profile['deployed_action_heads'] * 143048, f'Model head size differs: {name}')
        sources = [metadata['head_source_sha256']]
        if profile['deployed_action_heads'] == 2:
            sources.append(metadata['continuation_head_source_sha256'])
        check(sources == profile['head_source_sha256'], f'Model provenance differs: {name}')
        for file, digest in profile['model_files_sha256'].items():
            check(metadata['files'][file] == digest and sha(directory / file) == digest, f'Model file differs: {name}/{file}')
            verified += 1
    print(f'PASS: delivered source lock, native parameters, {len(profiles)} profiles, {verified} model files verified')
    if not args.artifacts:
        print('Model payloads not checked; use --artifacts with Inbox mounted. No audio or training executed.')


if __name__ == '__main__':
    main()
