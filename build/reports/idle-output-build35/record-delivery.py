"""Record the verified Build 35 package with the existing release profile schema."""
import copy
import hashlib
import json
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
root = here.parents[2]
evidence = json.loads((here/'verification.json').read_text())
package = Path(sys.argv[1])
assert evidence['build'] == 35 and package.is_file()
assert evidence['disk_image_verified'] and evidence['mounted_payload_matches_build']
assert evidence['model_payloads_and_icon_match_build34']
assert evidence['size_bytes'] == package.stat().st_size
registry_path = root/'config/processing-profiles.json'
registry = json.loads(registry_path.read_text())
assert registry['delivered_profile'] == 'build34'
profile = copy.deepcopy(registry['profiles']['build34'])
profile.update(build_number=35, installer={'path':str(package), 'sha256':evidence['sha256']})
profile['source_idle_supervision'].update(
    evidence='fresh selected-app Core Audio output activity with unresolved playing processes counted separately',
    verified_stopped_outputs_allow_idle_during_identity_retry=True)
registry['profiles']['build35'] = profile
registry['delivered_profile'] = 'build35'
changed = set()
for path, previous in registry['delivered_source_sha256'].items():
    current = hashlib.sha256((root/path).read_bytes()).hexdigest()
    if current != previous:
        changed.add(path)
        registry['delivered_source_sha256'][path] = current
assert changed == {'Tools/AudioProbe/main.mm','App/Diagnostics.swift'}, changed
registry_path.write_text(json.dumps(registry,ensure_ascii=False,indent=2)+'\n')

release_notes = root/'docs/v0.2/STAGE3_TODO.md'
contents = release_notes.read_text()
note = (
    '2026-11-25 Build35 已交付。Core Audio 已确认停播时，暂未复核身份的进程不再触发回调超时误报。'
    '接入保持等待，应用再次播放时自动恢复处理。诊断导出增加待复核进程及其中正在输出的数量。'
    f'{evidence["ctest_passed"]} 项 CTest、Developer ID 签名和只读 DMG 核验通过，包内模型与 Build34 的摘要一致。'
    f'飞书配 AirPods 的会议结束场景待实机复测。包 `{package}`，SHA256 `{evidence["sha256"]}`。'
    '核验见 [Build35 记录](../../build/reports/idle-output-build35/verification.json)。'
)
heading, rest = contents.split('\n\n',1)
release_notes.write_text(heading+'\n\n'+note+'\n\n'+rest)
