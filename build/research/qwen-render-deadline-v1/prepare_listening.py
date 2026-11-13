from pathlib import Path
import hashlib
import json
import numpy as np
import soundfile as sf

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PRIOR=ROOT/'build/reports/onset-adapted-build22-v1'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    result=read(HERE/'evaluation.json');assert result['passed']
    previous=read(PRIOR/'full-listening.json');protocol=read(HERE/'protocol.json')
    original=ROOT/previous['audio']['original']['path']
    assert sha(original)==previous['audio']['original']['sha256']
    source,rate=sf.read(original,dtype='float32',always_2d=True)
    gain=np.fromfile(HERE/'data/native-replay/gain48.f32',dtype='<f4')
    assert source.shape==(5561280,2) and len(gain)==len(source) and rate==48000
    candidate=HERE/'data/optimized-full.wav';assert not candidate.exists()
    sf.write(candidate,source*gain[:,None],rate,subtype='FLOAT')
    decoded,sr=sf.read(candidate,dtype='float32',always_2d=True)
    assert sr==rate and np.array_equal(decoded,source*gain[:,None])
    audio={}
    for key,path in [('original',original),('baseline',ROOT/previous['audio']['candidate']['path']),('candidate',candidate)]:
        info=sf.info(path);assert info.frames==len(source) and info.samplerate==rate and info.channels==2
        audio[key]={'path':str(path.relative_to(ROOT)),'sha256':sha(path),'frames':info.frames,'sample_rate':rate,'channels':2}
    manifest={'schema':'hearlo-render-deadline-audition-v1','duration_sec':len(source)/rate,'audio':audio,
        'segments':previous['segments'],'model_sha256':previous['model_sha256'],'source_zip_sha256':previous['source_zip_sha256'],
        'native_trace_sha256':sha(HERE/'data/native-replay/inference.json'),'native_gain_sha256':sha(HERE/'data/native-replay/gain48.f32'),
        'source_buffer_ms':100,'fixed_digital_output_delay_ms':120,'render_defer_ms':protocol['render_defer_ms'],
        'trained_on_this_source':True,'new_training':False,'quality_accepted':False,'independent_blind_evaluation':False,
        'source_times_native_gain_exact':True,'normalization':False,'duration_changed':False,
        'scope':'A original; B prior Build22 real-time source-zero replay; C unchanged detector and DSP, with half-period deferred render in existing output queue. 20 ms callback prototype; not integrated into hardware worker or installer.'}
    raw=json.dumps(manifest,ensure_ascii=False,indent=2)+'\n';(HERE/'full-listening.json').write_text(raw)
    package=hashlib.sha256(raw.encode()).hexdigest()
    html=(PRIOR/'full.html').read_text().replace(sha(PRIOR/'full-listening.json'),package)
    html=html.replace('Build22 完整试听','连续静音优化 · 完整试听')
    html=html.replace('C 是<strong>Build22 千问 GPU＋静音</strong>完整回放的处理结果','C 是<strong>本次连续静音优化</strong>的整段处理结果')
    html=html.replace('B · 上次试听版本','B · 上次 Build22').replace('C · Build22 实际回放','C · 本次优化')
    a=html.index(' <p>C来自已完成的Build22');b=html.index('</details>',a)
    html=html[:a]+''' <p>B是上次Build22实际回放，C是本次播放时序优化的完整运行结果。模型和识别区间、阈值、静音范围及3毫秒边缘保持不变。</p>
 <p>这次利用原来就在等待输出的队列时间，让结果有更多机会赶在音频提交前到达。源缓冲仍100毫秒，20毫秒输出队列也保持，软件固定总延迟仍120毫秒。</p>
 <p>C逐采样使用本次实际运行记录的增益；原声与处理后均115.86秒，未归一化或缩短。这是20毫秒回调条件下的试听原型，尚未接入实机播放线程或替换安装包。</p>
 <p>本录音参与过动作头训练，仍可能漏处理或有边界误差；试听不等于独立质量或物理延迟验收。</p>
 <p><a href="/audio/original.wav">完整原声</a> · <a href="/audio/baseline.wav">上次Build22</a> · <a href="/audio/candidate.wav">本次完整处理后</a></p>
'''+html[b:]
    html=html.replace("draftKey='hearlo-build22-native-'","draftKey='hearlo-render-deadline-'")
    html=html.replace('name="transition"','name="transition" required')
    html=html.replace('C的停顿／过渡听感（可选）','C的“额”震音、断续')
    html=html.replace('暂不评价','请选择…').replace('自然，可以接受','未察觉震音或断续').replace('仍有突兀或破音','仍有明显震音、断续或破音')
    (HERE/'full.html').write_text(html)
    server=(PRIOR/'serve_listening.py').read_text().replace('PORT=57163','PORT=57164')
    server=server.replace('hearlo-build22-native-feedback-v1','hearlo-render-deadline-feedback-v1')
    server=server.replace("'build':22,","'experiment':'qwen-render-deadline-v1',")
    server=server.replace("in ('','natural','abrupt','uncertain')","in ('natural','abrupt','uncertain')")
    (HERE/'serve_listening.py').write_text(server)
    (HERE/'listening-preparation.json').write_text(json.dumps({'passed':True,'package_sha256':package,'frames':len(source),
        'source_times_native_gain_exact':True,'candidate_audio_sha256':audio['candidate']['sha256']},indent=2)+'\n')
    print('http://127.0.0.1:57164/',flush=True)

if __name__=='__main__':main()
