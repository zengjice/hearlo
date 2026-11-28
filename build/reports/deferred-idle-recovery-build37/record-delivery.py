"""Record the verified Build37 package in the existing release registry."""
import copy
import hashlib
import json
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
root = here.parents[2]
evidence = json.loads((here / 'verification.json').read_text())
package = Path(sys.argv[1])
assert evidence['build'] == 37 and package.is_file()
assert evidence['disk_image_verified'] and evidence['mounted_payload_matches_build']
assert evidence['model_payloads_and_icon_match_build36']
assert evidence['size_bytes'] == package.stat().st_size
registry_path = root / 'config/processing-profiles.json'
registry = json.loads(registry_path.read_text())
assert registry['delivered_profile'] == 'build36'
profile = copy.deepcopy(registry['profiles']['build36'])
profile.update(build_number=37, installer={'path': str(package), 'sha256': evidence['sha256']})
profile['source_idle_supervision'].update(
    recovery_defers_route_until_verified_playing=True,
    idle_recovery_observation_deadline_ms=1000)
registry['profiles']['build37'] = profile
registry['delivered_profile'] = 'build37'
changed = set()
for path, prior in registry['delivered_source_sha256'].items():
    current = hashlib.sha256((root / path).read_bytes()).hexdigest()
    if current != prior:
        changed.add(path)
        registry['delivered_source_sha256'][path] = current
assert changed == {'Bridge/BridgeController.mm', 'Bridge/PlaybackWatchdog.hpp', 'Tools/AudioProbe/main.mm', 'App/AppModel.swift', 'App/Diagnostics.swift'}, changed

notes = root / 'docs/v0.2/STAGE3_TODO.md'
heading, rest = notes.read_text().split('\n\n', 1)
note = (
    '2026-11-25 Build37 已交付。异机 Build36 诊断确认已重试一次，新路由准备完成后在 AudioDeviceStart 阶段超时，回调仍是零帧。'
    '恢复进程先观察选中的应用，界面显示「等待应用播放」。确认恢复播放后才启动音频设备，等待期间可以手动停止，播放中的回调时限保持 500 毫秒。'
    '本机原生探针确认等待时不打开音频设备、可正常停止，并能在测试应用开始静音播放后发起接入。受控测试覆盖两轮恢复、等待中停止、监测中断和播放中回调中断。'
    f'{evidence["ctest_passed"]} 项 CTest、Developer ID 签名及只读 DMG 核验通过，模型与图标和 Build36 的摘要一致。'
    f'飞书配 AirPods 的会议结束场景待实机复测。包 `{package}`，SHA256 `{evidence["sha256"]}`。'
    '核验见 [Build37 记录](../../build/reports/deferred-idle-recovery-build37/verification.json)。'
)
profiles = root / 'docs/v0.2/PROCESSING_PROFILES.md'
contents = profiles.read_text().replace('**Build36**（登记ID `build36`）', '**Build37**（登记ID `build37`）')
contents = contents.replace('已确认停播后若进度报告中断，每轮自动重建一次接入。',
    '已确认停播后若进度报告中断，关闭旧接入并等待应用重新播放。确认播放后每轮重建一次接入。', 1)
contents = (contents.replace('所有17个profile', '所有18个profile').replace('当前十七个profile', '当前十八个profile')
    .replace('登记在Build36', '登记在Build37').replace('Build26至36', 'Build26至37'))
registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2) + '\n')
notes.write_text(heading + '\n\n' + note + '\n\n' + rest)
profiles.write_text(contents)
