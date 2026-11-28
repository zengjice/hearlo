"""Record the verified Build36 package in the existing release registry."""
import copy
import hashlib
import json
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
root = here.parents[2]
evidence = json.loads((here / 'verification.json').read_text())
package = Path(sys.argv[1])
assert evidence['build'] == 36 and package.is_file()
assert evidence['disk_image_verified'] and evidence['mounted_payload_matches_build']
assert evidence['model_payloads_and_icon_match_build35']
assert evidence['size_bytes'] == package.stat().st_size
registry_path = root / 'config/processing-profiles.json'
registry = json.loads(registry_path.read_text())
assert registry['delivered_profile'] == 'build35'
profile = copy.deepcopy(registry['profiles']['build35'])
profile.update(build_number=36, installer={'path': str(package), 'sha256': evidence['sha256']})
profile['source_idle_supervision'].update(
    same_route_retry_after_idle_progress_timeout=True,
    max_retries_per_idle_episode=1,
    retry_rearmed_by_fresh_playing_observation_and_audio=True)
registry['profiles']['build36'] = profile
registry['delivered_profile'] = 'build36'
changed = set()
for path, prior in registry['delivered_source_sha256'].items():
    current = hashlib.sha256((root / path).read_bytes()).hexdigest()
    if current != prior:
        changed.add(path)
        registry['delivered_source_sha256'][path] = current
assert changed == {'Bridge/BridgeController.mm', 'App/AppModel.swift', 'App/Diagnostics.swift'}, changed

notes = root / 'docs/v0.2/STAGE3_TODO.md'
heading, rest = notes.read_text().split('\n\n', 1)
note = (
    '2026-11-25 Build36 已交付。异机 Build35 诊断确认飞书的 3 个音频进程均已停播，'
    '随后后台超过 500 毫秒没有新进度报告，接入因此断开。'
    'Build36 在同一轮已确认停播后自动重建接入一次。确认音频恢复后，下次停播可以再次恢复。'
    '受控测试覆盖连续两轮停播与恢复、持续不上报，以及播放中失去回调。诊断新增 `idle_recovery_attempts`。'
    f'{evidence["ctest_passed"]} 项 CTest、Developer ID 签名及只读 DMG 核验通过，模型与图标和 Build35 的摘要一致。'
    f'飞书配 AirPods 的会议结束场景待实机复测。包 `{package}`，SHA256 `{evidence["sha256"]}`。'
    '核验见 [Build36 记录](../../build/reports/idle-recovery-build36/verification.json)。'
)
profiles = root / 'docs/v0.2/PROCESSING_PROFILES.md'
contents = profiles.read_text().replace('**Build35**（登记ID `build35`）', '**Build36**（登记ID `build36`）')
contents = contents.replace('飞书退出视频的实机场景待复测。',
    '已确认停播后若进度报告中断，每轮自动重建一次接入。飞书退出视频的实机场景待复测。', 1)
contents = (contents.replace('所有16个profile', '所有17个profile').replace('当前十六个profile', '当前十七个profile')
    .replace('登记在Build35', '登记在Build36').replace('Build26至35', 'Build26至36'))
registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2) + '\n')
notes.write_text(heading + '\n\n' + note + '\n\n' + rest)
profiles.write_text(contents)
