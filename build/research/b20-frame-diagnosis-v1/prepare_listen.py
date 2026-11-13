"""Render full-length same-replay A/B only after the fixed KEEP screens pass."""
from pathlib import Path
import hashlib
import importlib.util
import json
import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = ROOT/'build/reports/meeting-07b63f3c-b20-v1'


def read(path):
    return json.loads(path.read_text())


def main():
    assert read(HERE/'continuation-result.json')['passed']
    if (HERE/'listening.json').exists():
        raise ValueError('Preserve the published audition.')
    spec = importlib.util.spec_from_file_location('gain_audit', OLD/'audit.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    pcm, rate = sf.read(OLD/'data/audio/original.wav', dtype='float32', always_2d=True)
    assert rate == 48000 and len(pcm) == 5561280
    commands = read(HERE/'continuation-commands.json')
    gains, hashes = {}, {}
    for name in ('baseline', 'candidate'):
        gains[name] = module.replay(commands[name], 0, len(pcm), instant=False)
        output = pcm*gains[name][:, None]
        path = HERE/'data'/f'{name}.wav'
        sf.write(path, output, rate, subtype='FLOAT')
        check, sr = sf.read(path, dtype='float32', always_2d=True)
        assert sr == rate and np.array_equal(check, output)
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    human = read(ROOT/'datasets/2026-11-11-b20-v1/manifests/boundary-priority-v1.json')
    scores = []
    for part in human['saved'].values():
        for a in part['annotations']:
            if a['label'] != 'weaken':
                continue
            metrics = {}
            for name, gain in gains.items():
                cut = gain[a['start']:a['end']]
                dry = module.spans(cut == 1)
                metrics[name] = {'zero_fraction': float((cut == 0).mean()),
                                 'at_least_6db_fraction': float((cut <= 10**(-6/20)).mean()),
                                 'dry_runs_including_single_sample_edges': len(dry),
                                 'dry_gaps_at_least_10ms': int(((dry[:, 1]-dry[:, 0]) >= 480).sum()),
                                 'dry_ms': int((cut == 1).sum())/48}
            scores.append({'id': part['id'], **metrics})
    result = {'schema': 'hearlo-b20-continuation-audition-v1', 'duration_sec': len(pcm)/rate,
              'audio_sha256': hashes, 'source_zip_sha256': read(OLD/'listen/recording.json')['source_zip_sha256'],
              'source_audio_sha256': human['source_audio_sha256'], 'targets': scores,
              'additional_changed_ms': int((gains['candidate'] != gains['baseline']).sum())/48,
              'source_buffer_ms': 100, 'fade_ms': 3, 'pcm_roundtrip_exact': True,
              'training': False, 'product_changed': False, 'listening_confirmed': False,
              'scope': 'Both processed tracks use the locally reconstructed stream and original reply arrival clocks. Not B20 recorded output; first six seconds lack prior stream context. Three review windows have exact original candidates.'}
    (HERE/'listening.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    info = read(OLD/'listen/recording.json')
    info['muted_sec'] = int((gains['baseline'] == 0).sum())/rate
    info['muted_intervals'] = [{'start_sec': int(a)/rate, 'end_sec': int(b)/rate}
                               for a,b in module.spans(gains['baseline'] == 0)]
    (HERE/'recording.json').write_text(json.dumps(info, ensure_ascii=False, indent=2)+'\n')
    html = (OLD/'listen/declick.html').read_text()
    replacements = {
        'B20 静音边缘对照': '填充音连续处理对照',
        '<h1>静音边缘对照</h1>': '<h1>填充音连续处理对照</h1>',
        '新增 C 版：同一识别结果、同一到达时刻，仅在静音两端加 3 毫秒过渡，中间仍完全静音。<br>此对照只验证硬切破音，不补漏检、不填预测空隙。尚未装入产品。':
            'B、C 使用同一模型重放。C 在已确认的填充音中减少短暂恢复原声；两版都使用 3 毫秒静音过渡。<br>优先跳到第二、三处比较。第一处开头的漏处理仍未解决，尚未装入产品。<br>C 在第一、三处结尾还各多处理约 40、20 毫秒，请同时留意后面的正常词。',
        'B · B20 实录': 'B · 当前规则重放', 'C · 短边缘过渡': 'C · 连续处理试验',
        '/audio/b20-processed.wav': '/audio/baseline.wav', '/audio/declick-3ms.wav': '/audio/candidate.wav',
        '优先对照这两处': '优先听你已确认的第二、三处',
        '从 0:15 开始 · 硬切边缘': '从 0:52 开始 · 第二处', '从 1:02 开始 · 断续预测': '从 1:02 开始 · 第三处',
        '这里只是信号分析定位，不是已确认的填充音标签。可先听 B，再后退 5 秒切 C。':
            '不用重新标边界。先听 B，再后退 5 秒切 C，比较填充音是否更连贯地消失、正常词是否受影响。',
        '与 B20 相比，C 版破音或断续：': '与 B 相比，C 版残留或断续：',
        'A、B 为包内实录。C 使用同命令和到达时刻经原生增益代码重放，不是重新识别，不扩大处理范围。没有新增延迟、归一化或时间删除。这里是本次采样的全部内容，不代表整场会议。':
            'A 为完整原声，B、C 为本机重放，均保留 115.86 秒原时长和音量。由于缺少录音前的模型状态，开头 6 秒不能用来判断与现场 B20 的差别。此次只验证连续性的小幅改进，不代表漏检和边界问题已全部解决。',
        '打开完整 B20 处理后 WAV': '打开完整连续处理试验 WAV',
        'href="/audio/baseline.wav"': 'href="/audio/candidate.wav"',
        'seek(15)': 'seek(52)',
        'ca717f16b175f67cef9286aba96d659c216607243a7faad5feb3233deeb0d101': hashes['candidate']
    }
    for before, after in replacements.items():
        assert before in html, before
        html = html.replace(before, after)
    (HERE/'listen.html').write_text(html)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
