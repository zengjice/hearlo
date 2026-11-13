from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PRIOR = ROOT / 'build/research/qwen-b20-onset-adaptation-v1'


def read(path): return json.loads(path.read_text())
def write(path, value): path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    delivery = read(HERE / 'delivery.json')
    gain = read(HERE / 'gain-verification.json')
    native = gain['native_product']
    assert delivery['passed'] and gain['passed'] and native['fixed_arrival_gain_exact']
    for name, digest in read(HERE / 'source-files.json').items(): assert sha(ROOT / name) == digest, name
    scope = read(HERE / 'scope.json')
    scope.update(status='signed, full replay verified, packaged and read-only mounted; not installed automatically', delivery='delivery.json')
    write(HERE / 'scope.json', scope)
    report = f'''# Build22：新单动作头与及时相接静音修复

2026-11-12，已签名打包并核验，没有自动安装。安装入口 `{delivery['file']}`，{delivery['bytes']:,}字节，实体位于Inbox。
SHA256：`{delivery['sha256']}`。arm64/macOS14.2+，命名空间com.gravtice.hearlo，当前团队2DD2PWDD7Y；工程试用未公证。

## 采用的变化

- 千问替换为已试听的新单动作头：NPZ `44f7285c45ca82b866495d72d60f502f29abaf3e3fa3e67e5d6471f8b0d251df`，ONNX `e80428ac6f07dad1abf3f05795c53a2604ceae2230d44424717e0725ff81b695`。固定Qwen音频骨干和143048参数单头架构；本轮没有再次训练。轻量模型、编码器/前端资源逐SHA保持。
- 静音的两个区间及时到达、首尾相接且前一恢复尚未播放时，合成连续包络；修复此前只允许重叠、不允许相接的条件。没有扩张区间，哪怕一帧真实间隙也保留。迟到结果不强行回到零，轻柔/强力原包络不变。
- 阈值、100ms源缓冲、两端3ms静音过渡、静音等时长、GPU部署以及Build19全段诊断与第二次采样修复保持。

## 效果证据与仍有的问题

新动作头来自一次旧281 Train＋97.3秒会议＋新会议3处正范围适配。已确认三处的实际≥6dB覆盖80.26→98.40%、94.28→100%、85.78→99.91%，第一处开头缺口241.48→21.48ms。用户反馈残留更少、未察觉正常词受影响、整体过渡自然，但仍有漏处理和偏后的少量破音。这里只是训练来源与有限主观反馈，不能据此宣称整场召回率。

原边界扩张检查失败（新增标注外处理60/118.5ms）保留。按用户既有MVP试用取舍，试听后单独记录事后继续核验决定；50个曝光Dev保留原20/24，无新增已知KEEP或正常保护范围接触。不是原协议重新通过或独立验收。

在同模型、同到达完整115.86秒回放上，本次包络修正仅改变24.97502–24.98102秒的288帧，消掉及时相接处3ms非深压小缝；实际接受范围外变化0。**95.76/96.44秒的迟到小缝未修复**，部分模型分数短暂转负后才改判，不能靠无外扩的合并逻辑消除。

另验证的一次8ms外延尾部可将这些短促恢复峰值从1降到0.4029（约−7.9dB），但让旧会议已标正常语音新增23.938ms受压、其中12ms≥6dB，按预定条件停止，没有继续Dev/扫参数，未装入产品。详见 `../../research/qwen-mute-tail-v1/RESULTS.md`。

## 验证

- 新相接单测先在Build21旧库明确失败，修复后通过；覆盖及时相接、回调分块、一帧间隙、迟到恢复与命令计数。完整51项CTest和4项ASan/UBSan通过。
- 331个旧Train/Dev上下文及旧97.3秒会议，同命令/输入可用性时刻下，衔接修正没有新增任何已标正常语音增益变化；接受范围外不变、已有压低不撤回。两模型×轻柔/强力四组包络逐采样不变。
- 新单头此前52流24955查询ONNX逐格/确认一致性与隔离GPU部署验证已通过。本次签名后的完整GPU/XPC回放{native['completed']}/{native['requests']}请求完成、{native['accepted_spans']}条命令；无超时、失败、分析丢弃/跳过、过期或拒绝。回压{native['backpressure_pauses']}次，原生实际增益与同命令/到达CAPI重放逐采样一致。
- 本次推理往返P95 {native['request_round_trip_p95_ms']:.3f}ms，测试固定输出延迟{native['fixed_output_delay_frames48']/48:.0f}ms（100ms源缓冲＋20ms回调）；不是物理端到端延迟，也不是另一台Mac性能保证。冷启动输入相位不同，不把命令数与试听465条直接比较准确率。
- 主App/后台/XPC均Build22，当前团队签名、arm64架构、仅Qwen头及其元数据变化、无原会议/训练缓存入包、DMG只读挂载后全部App文件一致，均通过。

## 使用与下一步

完全退出旧版及后台，覆盖安装，选“千问GPU（实验）＋静音”，等模型准备完成后试用。已有完整试听页 http://127.0.0.1:57162/ 保持，权重与本包相同，该页没有替换本次24.98秒的微小包络修正。

本轮交付新模型拟合改善和确定的相接缺陷修正；迟到小缝、剩余漏检、未知边界扩张、其他会议泛化及物理延迟仍待。下一步优先基于Build22实际录音定位重复的短暂负分数/迟到，已有标签继续复用；不把未审位置盲目扩成静音或负例，不自动重训。
'''
    (HERE / 'RESULTS.md').write_text(report)
    summary = f"2026-11-12 Build22已交付：采用已试听的新单动作头，修复及时相接静音区间之间多余的恢复，范围不外扩；原100ms缓冲/3ms边缘保持。51项CTest、4项ASan/UBSan、331上下文及旧会议正常增益不变、签名GPU全长{native['completed']}/{native['requests']}完成、往返P95 {native['request_round_trip_p95_ms']:.3f}ms及只读DMG核验通过。95.76/96.44秒迟到小缝和剩余漏检仍在；8ms外延尾部因新增正常深压12ms停止，未采用。原新模型边界超限失败保留，按用户MVP取舍交付试用，不代表完整质量/物理延迟验收。安装入口 `{delivery['file']}`，报告 `build/reports/onset-adapted-build22-v1/RESULTS.md`；以下为历史记录。"
    for name in ('README.md', 'docs/v0.2/STAGE2_TODO.md', 'docs/v0.2/MODEL_EXPERIMENT_PLAN.md'):
        path = ROOT / name
        parts = path.read_text().split('\n\n', 1)
        path.write_text(parts[0] + '\n\n' + summary + '\n\n' + parts[1])
    path = PRIOR / 'RESULTS.md'
    lines = path.read_text().split('\n\n', 1)
    path.write_text(lines[0] + '\n\n' + '2026-11-12 后续：该固定新头已随Build22交付工程试用，另修及时相接静音；原失败仍保留，8ms外延尾部未采用。交付和验证见 `../../reports/onset-adapted-build22-v1/RESULTS.md`。以下为当时研究记录。\n\n' + lines[1])
    dataset = ROOT / 'datasets/2026-11-11-b20-v1'
    manifest = read(dataset / 'manifests/onset-adaptation-v1.json')
    manifest.update(product_changed=True, trial_build=22, trial_delivery=delivery['file'], independent_blind_test=False)
    write(dataset / 'manifests/onset-adaptation-v1.json', manifest)
    write(dataset / 'manifests/build22-release.json', {'schema':'hearlo-trial-model-release-v1',
        'build':22,'model_sha256':scope['head_npz_sha256'],'feedback_sha256':scope['source_feedback_sha256'],
        'report':'build/reports/onset-adapted-build22-v1/RESULTS.md','delivery_sha256':delivery['sha256'],
        'original_training_gate_passed':False,'quality_accepted':False,'new_training':False,
        'installed_automatically':False,'source_buffer_ms':100})
    path = ROOT / 'datasets/2026-11-10-single-head-v1/training-runs.json'
    runs = read(path)
    for row in runs['runs']:
        if row['model_sha256'] == scope['head_npz_sha256']: row.update(product_changed=True, trial_build=22)
    write(path, runs)
    print('Build22 documentation and data-release bindings finalized', flush=True)


if __name__ == '__main__': main()
