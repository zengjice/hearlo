"""Expose the completed signed Build22 GPU replay as a full-length audition."""
from pathlib import Path
import hashlib
import json

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PRIOR = ROOT / 'build/research/qwen-b20-onset-adaptation-v1'


def read(path): return json.loads(path.read_text())
def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    delivery = read(HERE / 'delivery.json')
    verification = read(HERE / 'gain-verification.json')
    trace = read(HERE / 'native-replay/inference.json')
    assert delivery['passed'] and verification['native_product']['fixed_arrival_gain_exact']
    assert trace['model'] == 'qwen-metal' and trace['processing_strength'] == 'mute'
    assert trace['requests'] == trace['completed'] == 5793 and not trace['failure']
    source_path = ROOT / 'build/reports/meeting-07b63f3c-b20-v1/data/audio/original.wav'
    assert sha(source_path) == '4b9a37323082e35c9fa2b32208994fffa2083f8af053830f3148c79f12f56b5f'
    source, rate = sf.read(source_path, dtype='float32', always_2d=True)
    gain_path = HERE / 'native-replay/gain48.f32'
    gain = np.fromfile(gain_path, dtype='<f4')
    assert len(gain) == len(source) == 5561280 and rate == 48000
    assert np.all(np.isfinite(gain)) and np.all((gain >= 0) & (gain <= 1))
    candidate_path = HERE / 'data/native-build22.wav'
    assert not candidate_path.exists()
    sf.write(candidate_path, source * gain[:, None], rate, subtype='FLOAT')
    decoded, decoded_rate = sf.read(candidate_path, dtype='float32', always_2d=True)
    assert decoded_rate == rate and np.array_equal(decoded, source * gain[:, None])
    base = read(PRIOR / 'full-listening.json')
    audio = {}
    for name, path in [('original', source_path), ('baseline', PRIOR / 'data/candidate.wav'), ('candidate', candidate_path)]:
        info = sf.info(path)
        assert info.frames == len(source) and info.samplerate == rate and info.channels == 2
        audio[name] = {'path': str(path.relative_to(ROOT)), 'sha256': sha(path), 'frames': info.frames,
                       'sample_rate': rate, 'channels': 2}
    manifest = {'schema': 'hearlo-build22-native-audition-v1', 'build': 22, 'duration_sec': len(source) / rate,
        'audio': audio, 'segments': base['segments'], 'model_sha256': base['model_sha256'],
        'source_zip_sha256': base['source_zip_sha256'], 'native_trace_sha256': sha(HERE / 'native-replay/inference.json'),
        'native_gain_sha256': sha(gain_path), 'delivery_sha256': delivery['sha256'],
        'source_pcm_times_native_gain_exact': True, 'normalization': False, 'duration_changed': False,
        'new_training_or_encoder_run_this_step': False, 'source_buffer_ms': 100,
        'scope': 'A original; B previous listened candidate at recorded arrival/long-stream phase; C completed signed Build22 native GPU replay from source-zero cold state. B/C timing and phase differ, so differences are not solely the touching-envelope fix.',
        'trained_on_this_source': True, 'independent_blind_evaluation': False, 'quality_accepted': False}
    raw = json.dumps(manifest, ensure_ascii=False, indent=2) + '\n'
    (HERE / 'full-listening.json').write_text(raw)
    package = hashlib.sha256(raw.encode()).hexdigest()
    old_package = sha(PRIOR / 'full-listening.json')
    html = (PRIOR / 'full.html').read_text().replace(old_package, package)
    html = html.replace('新模型完整音频对照', 'Build22 完整试听')
    html = html.replace('新版采用<strong>新动作头＋连续确认＋3毫秒静音过渡</strong>，保持原时间轴。',
        'C 是<strong>Build22 千问 GPU＋静音</strong>完整回放的处理结果，保持原时间轴。')
    html = html.replace('B · Build21对照', 'B · 上次试听版本').replace('C · 新模型＋优化', 'C · Build22 实际回放')
    html = html.replace('第一处 · 0:35.7', '第一处 · 0:35.7').replace('<div class="row" id="targets">',
        '<div class="row" id="targets"><button type="button" data-time="93" disabled>后半段疑点 · 1:33</button>')
    html = html.replace('const players=', 'const players=', 1).replace('let active=players[0];',
        'let active=players[2];players.forEach(p=>p.hidden=p!==active);versions.forEach((b,i)=>b.setAttribute("aria-pressed",i===2));')
    old_details = html.index(' <p>B、C均为本地规则回放')
    details_end = html.index('</details>', old_details)
    html = html[:old_details] + ''' <p>C来自已完成的Build22签名GPU完整回放，逐采样采用该次播放端记录的实际增益；不是只改标注区间。原声和处理后均115.86秒，未归一化或缩短。本次复用该完整回放，无需再跑模型。</p>
 <p>B是上次试听版本，沿用原录音的流状态与到达时序；C从录音起点重新开始推理，因此B/C差异同时包含运行时序和起始状态，不全是相接修复的效果。录制前上下文无法恢复。</p>
 <p>本录音参与过动作头训练；仍可能漏处理、边界不准或出现短促回声。试听不等于独立准确率验收。</p>
 <p><a href="/audio/original.wav">完整原声</a> · <a href="/audio/baseline.wav">上次试听版本</a> · <a href="/audio/candidate.wav">Build22完整处理后</a></p>
''' + html[details_end:]
    html = html.replace("draftKey='hearlo-onset-full-'", "draftKey='hearlo-build22-native-'")
    (HERE / 'full.html').write_text(html)
    server = (PRIOR / 'serve_full.py').read_text().replace('PORT=57162', 'PORT=57163')
    server = server.replace('hearlo-onset-full-feedback-v1', 'hearlo-build22-native-feedback-v1')
    server = server.replace("'model_sha256':manifest['model_sha256']", "'build':22,'native_trace_sha256':manifest['native_trace_sha256'],'model_sha256':manifest['model_sha256']")
    (HERE / 'serve_listening.py').write_text(server)
    (HERE / 'listening-preparation.json').write_text(json.dumps({'passed': True, 'package_sha256': package,
        'frames': len(source), 'duration_sec': len(source)/rate, 'native_gain_applied_exactly': True,
        'new_model_run': False, 'candidate_audio_sha256': audio['candidate']['sha256']}, indent=2) + '\n')
    print('http://127.0.0.1:57163/', package, flush=True)


if __name__ == '__main__': main()
