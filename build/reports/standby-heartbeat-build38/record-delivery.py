"""Record the verified Build38 package in the existing release registry."""
import copy
import hashlib
import json
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
root = here.parents[2]
evidence = json.loads((here / 'verification.json').read_text())
package = Path(sys.argv[1])
assert evidence['build'] == 38 and package.is_file()
assert evidence['disk_image_verified'] and evidence['mounted_payload_matches_build']
assert evidence['model_payloads_and_icon_match_build37']
assert evidence['size_bytes'] == package.stat().st_size
registry_path = root / 'config/processing-profiles.json'
registry = json.loads(registry_path.read_text())
assert registry['delivered_profile'] == 'build37'
profile = copy.deepcopy(registry['profiles']['build37'])
profile.update(build_number=38, installer={'path': str(package), 'sha256': evidence['sha256']})
supervision = profile['source_idle_supervision']
supervision['idle_recovery_report_deadline_ms'] = supervision.pop('idle_recovery_observation_deadline_ms')
supervision['idle_recovery_scan_isolated_from_heartbeat'] = True
registry['profiles']['build38'] = profile
registry['delivered_profile'] = 'build38'
changed = set()
for path, prior in registry['delivered_source_sha256'].items():
    current = hashlib.sha256((root / path).read_bytes()).hexdigest()
    if current != prior:
        changed.add(path)
        registry['delivered_source_sha256'][path] = current
assert changed == {'Bridge/BridgeController.mm', 'Bridge/PlaybackWatchdog.hpp', 'Tools/AudioProbe/main.mm', 'App/Diagnostics.swift'}, changed

notes = root / 'docs/v0.2/STAGE3_TODO.md'
heading, rest = notes.read_text().split('\n\n', 1)
note = (
    '2026-11-26 Build38 已交付。异机 Build37 诊断显示恢复进程在首个音源观测之前因心跳超时退出。原生回归注入 1.5 秒 Core Audio 查询，在旧代码复现退出码 75。'
    '等待恢复时，音源查询在独立队列运行。等待进程持续收发心跳，可接受暂停和停止，只有有效的播放观测才能触发接入。'
    '查询较慢时界面显示「正在确认应用播放状态」；诊断记录查询已等待时长和超时所处阶段。'
    f'{evidence["ctest_passed"]} 项 CTest、Developer ID 签名及只读 DMG 核验通过，模型与图标和 Build37 的摘要一致。'
    f'飞书配 AirPods 的退会和重新播放待实机复测。包 `{package}`，SHA256 `{evidence["sha256"]}`。'
    '核验见 [Build38 记录](../../build/reports/standby-heartbeat-build38/verification.json)。'
)
profiles = root / 'docs/v0.2/PROCESSING_PROFILES.md'
contents = profiles.read_text().replace('**Build37**（登记ID `build37`）', '**Build38**（登记ID `build38`）')
contents = contents.replace('确认播放后每轮重建一次接入。',
    '等待期间音源查询与心跳分开，确认播放后每轮重建一次接入。', 1)
contents = (contents.replace('所有18个profile', '所有19个profile').replace('当前十八个profile', '当前十九个profile')
    .replace('登记在Build37', '登记在Build38').replace('Build26至37', 'Build26至38'))
registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2) + '\n')
notes.write_text(heading + '\n\n' + note + '\n\n' + rest)
profiles.write_text(contents)
