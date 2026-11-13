import hashlib
import json
import numpy as np
import soundfile as sf
from support import *

def main():
    assert c.read(HERE/'native-verification.json')['passed']
    prior=HERE.parent/'qwen-render-deadline-v1'
    previous=c.read(prior/'full-listening.json');runtime=c.read(HERE/'runtime.json')
    original=ROOT/previous['audio']['original']['path'];assert c.sha(original)==previous['audio']['original']['sha256']
    source,rate=sf.read(original,dtype='float32',always_2d=True)
    gain=np.fromfile(OUT/'native-replay/gain48.f32',dtype='<f4')
    assert source.shape==(5561280,2) and len(gain)==len(source) and rate==48000
    candidate=HERE/'data/optimized-full.wav';assert not candidate.exists()
    sf.write(candidate,source*gain[:,None],rate,subtype='FLOAT')
    decoded,sr=sf.read(candidate,dtype='float32',always_2d=True)
    assert sr==rate and np.array_equal(decoded,source*gain[:,None])
    audio={}
    for key,path in [('original',original),('baseline',ROOT/previous['audio']['candidate']['path']),('candidate',candidate)]:
        info=sf.info(path);assert info.frames==len(source) and info.samplerate==rate and info.channels==2
        audio[key]={'path':str(path.relative_to(ROOT)),'sha256':c.sha(path),'frames':info.frames,'sample_rate':rate,'channels':2}
    assert audio['baseline']['sha256']==previous['audio']['candidate']['sha256']
    manifest={'schema':'hearlo-guarded-continuity-audition-v1','duration_sec':len(source)/rate,'audio':audio,
        'segments':previous['segments'],'model_sha256':runtime['head_sha256'],'model_hash_artifact':'two-head ONNX',
        'entry_head_npz_sha256':runtime['old_head_sha256'],'continuation_head_npz_sha256':runtime['continuation_head_sha256'],
        'source_zip_sha256':previous['source_zip_sha256'],'native_trace_sha256':c.sha(OUT/'native-replay/inference.json'),
        'native_gain_sha256':c.sha(OUT/'native-replay/gain48.f32'),'deployed_action_heads':2,'shared_gpu_encoders':1,
        'source_buffer_ms':100,'fixed_digital_output_delay_ms':120,'render_defer_ms':10,
        'trained_on_this_source':True,'new_training':True,'quality_accepted':False,'independent_blind_evaluation':False,
        'limited_audition_gate_passed':True,'single_head_dev_gate_passed':False,'unseen_phase_boundary_gate_passed':False,
        'heldout_origin_tail_growth_ms':60,'source_times_native_gain_exact':True,'normalization':False,'duration_changed':False,
        'scope':'A original; B last listened scheduling prototype; C original strict-entry head with adapted adjacent-continuation head. One shared F32 Metal encoder, unchanged render prototype and 3ms in-span edges. Not an installer or hardware-worker integration.'}
    save('full-listening.json',manifest);package=c.sha(HERE/'full-listening.json')
    html=(prior/'full.html').read_text().replace(c.sha(prior/'full-listening.json'),package)
    html=html.replace('连续静音优化 · 完整试听','填充音连续性改善 · 完整试听')
    html=html.replace('本次连续静音优化','本次填充音连续性改善').replace('B · 上次 Build22','B · 上次试听版本').replace('C · 本次优化','C · 本次连续性改善')
    a=html.index(' <p>B是上次Build22');b=html.index('</details>',a)
    html=html[:a]+''' <p>B是上次你反馈“震音比B有所改善”的完整版本。C保留相同的播放时序，改用旧头确认开始、新头辅助维持连续的方式，减少已命中填充音内部的漏处理。</p>
 <p>两个小动作头共用一个GPU音频骨干；新头不能单独开启静音。阈值、100毫秒源缓冲、120毫秒固定数字延迟与范围内3毫秒边缘保持不变。</p>
 <p>C逐采样使用本次实际运行记录的增益；完整115.86秒，没有归一化或删减时长。这是20毫秒回调的试听原型，尚未接入实机播放线程或替换安装包。</p>
 <p>本录音参与过训练，不能代表新会议效果。新头单独使用因一条正常语音新增60毫秒命中而停止；当前组合在已标正常语音上未新增命中，但另一播放起点仍出现60毫秒尾部扩张。因此目前仅交付试听，质量和物理延迟仍未验收。</p>
 <p><a href="/audio/original.wav">完整原声</a> · <a href="/audio/baseline.wav">上次试听版本</a> · <a href="/audio/candidate.wav">本次完整处理后</a></p>
'''+html[b:]
    html=html.replace("draftKey='hearlo-render-deadline-'","draftKey='hearlo-guarded-continuity-'")
    html=html.replace('<div id="segments" class="row"></div>', '<p class="muted">也可核对三处未标注的小变化，确认是否影响正常词：</p><div class="row"><button type="button" data-time="14.8">0:14.8</button><button type="button" data-time="32.3">0:32.3</button><button type="button" data-time="95.3">1:35.3</button></div><div id="segments" class="row"></div>')
    (HERE/'full.html').write_text(html)
    server=(prior/'serve_listening.py').read_text().replace('PORT=57164','PORT=57165')
    server=server.replace('hearlo-render-deadline-feedback-v1','hearlo-guarded-continuity-feedback-v1').replace("'experiment':'qwen-render-deadline-v1'","'experiment':'qwen-guarded-continuity-v1'")
    server=server.replace("'original_boundary_gate_failed':True", "'original_boundary_gate_failed':True,'single_head_dev_gate_passed':False,'unseen_phase_boundary_gate_passed':False,'deployed_action_heads':2,'model_hash_artifact':'two-head ONNX'")
    (HERE/'serve_listening.py').write_text(server)
    (HERE/'verify_listening.py').write_text((prior/'verify_listening.py').read_text())
    save('listening-preparation.json',{'passed':True,'package_sha256':package,'frames':len(source),
        'source_times_native_gain_exact':True,'candidate_audio_sha256':audio['candidate']['sha256']})
    print('http://127.0.0.1:57165/',flush=True)

if __name__=='__main__':main()
