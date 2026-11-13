from support import *
import json
import shutil

def main():
    native=c.read(HERE/'native-verification.json');assert native['passed']
    assert c.read(HERE/'listening-http-verification.json')['passed']
    assert c.read(HERE/'browser-verification.json')['result']['result']['passed']
    result=c.read(HERE/'evaluation.json');runtime=c.read(HERE/'runtime.json');manifest=c.read(HERE/'full-listening.json')
    before=native['results']['baseline'];after=native['results']['candidate']
    report='''# 填充音连续维持试听候选（2026-11-13）

同一份115.86秒B20会议已生成A原声／B上次试听／C本次处理完整对照，http://127.0.0.1:57165/ 。这是针对用户反馈“震音比B有所改善，但残留差不多、仍断续”的一次后续实验。尚未替换Build22安装包，未集成设备播放线程。

## 改动与边界

先做一次真实前缀起点适配，单头在Train通过，但Dev context192新增60ms已知正常命中，0.5秒起点另有60ms未标尾部扩张，因此停止单头直接替换。训练与失败证据保留在相邻qwen-phase-continuity-v1，不把其失败改写为通过。

本候选是看到该失败后的受限组合：原44f7285头保持严格三格进入；只在已经相接的处理区间，允许原头或新c094dc6头的两格分数维持连续。出现真正间隔后重新要求原头严格进入，新头不能单独启动静音。两个固定小头共用一个F32 Metal音频编码器，不走ASR转录，不再训练或扫阈值。部署动作参数286,096；两个训练对象各143,048，未训练骨干。固定阈值0.005040474721221557。

播放仍使用上次通过的20ms回调、半周期提交原型；100ms源缓冲、20ms输出队列、120ms固定数字延迟保持，区间内3ms平滑静音边缘保持。没有延伸包络到预测范围外，也未对音频做归一化或缩短。

## 实测结果

| 三个人工确认区间 | B实际≥6dB覆盖 | C实际≥6dB覆盖 | B→C核心最长恢复原声 |
|---|---:|---:|---:|
'''
    for i,(a,b) in enumerate(zip(before['target_rows'],after['target_rows'],strict=True),1):
        report+=f"| {i} | {a['full_6db_coverage']*100:.2f}% | {b['full_6db_coverage']*100:.2f}% | {a['longest_core_recovery_ms']:.2f}→{b['longest_core_recovery_ms']:.2f}ms |\n"
    report+=f'''
以上是三个已标区间的实际增益覆盖，不是全场识别准确率。第三处300ms预测缺口被补齐；全段≤100ms恢复原声的空隙{before['short_gaps']}→{after['short_gaps']}，其中5ms空隙{before['five_ms_gaps']}→{after['five_ms_gaps']}，仍非完全消除。新预测增加640ms，其中560ms位于三个人工区间，80ms在未标片段16.038–16.078、33.478–33.498、96.498–96.518秒；页面有对应定位，需用户核对。

全长实际5793/5793请求、457条有序区间与缓存策略逐条一致；无请求超时、分析丢弃、回压、过期、拒绝或输出期限错过。单次调用往返P95 {after['p95_ms']:.3f}ms，最小渲染余量{after['render_margin_min_ms']:.3f}ms、最大DSP工作0.072ms。P95与B的27.148ms来自不同运行，不能归因于双头加速，也不等同于端到端物理延迟。

原生增益与C API重放逐采样一致；所有预测区间外增益均为1；FLOAT WAV逐采样等于完整原声乘本次实际增益，三版均5,561,280帧、48kHz双声道、115.86秒。尚未进行设备播放、飞书、物理延迟或新会议验收。

## 正常内容保护与未通过项

固定281 Train保留133/133、50已曝光Dev保留20/24的原半覆盖目标；旧97.3秒会议目标保留，新增已知KEEP/protected接触均0，解析零输入无命中。既存protected接触未消除；“无新增”不是全部正常语音无影响的证明。55流42,251查询的ONNX数值误差最大1.54e-5，逐格阈值与状态策略完全一致；4096组两步确认规则及进入/间隔/重置经ASan/UBSan检查。

组合对完整起点核心预测覆盖98.46/100/98.91%；裁去1秒后的第一处仍只有73.85%，因为原头未确认的入口不会由新头补开。未训练的0.5秒起点仍有60ms尾部扩张，跨起点边界门保持失败。它是相同会议的起点检查，不是独立留出会议。

仅“当前完整起点试听、已有正常标签无新增”的预先记录的受限门通过；完整单头门与另一起点边界门失败保持，quality_accepted=false。该录音参与适配；Dev已多次曝光且用于本次架构取舍，不作独立泛化宣称。

## 试听与下一步

A为完整原声；B严格指向57164用户刚听过的候选；C为本次实际完整重放。默认C暂停，支持同位置切换、七片段定位、从头播放、后退5秒、本机保存与草稿恢复；HTTP Range、错误请求拒绝与隔离临时反馈保存检查通过，浏览器三路载入/115.86秒/93秒同步切换/回零检查通过，没有伪造人工反馈。

先听C对比B，判断填充音残留、震音与正常词。若听感收益成立，优先把已冻结有效改动接入真实PlaybackWorker并检查期限/旁路/设备格式，再做试用包；后续训练不自动开启。若出现正常词损伤，先定位本次新增80ms及另一起点60ms尾部，不能直接放宽门或盲延长静音范围。

复现顺序：evaluate.py → deploy.py → run_native.py → verify_native.py → prepare_listening.py → verify_listening.py → serve_listening.py。每个正式输出使用独占创建，避免覆盖结果。训练模型、预测、原生轨迹/增益、试听音频、反馈绑定SHA见各JSON及数据集归档。大文件在Inbox，仓库通过data链接访问。
'''
    (HERE/'RESULTS.md').write_text(report)
    dataset=ROOT/'datasets/2026-11-11-b20-v1';evidence=dataset/'evidence/guarded-continuity-v1';evidence.mkdir(exist_ok=False)
    for file in ['protocol.json','evaluation.json','export-verification.json','runtime.json','native-protocol.json','native-verification.json',
                 'new-spans-audit.json','full-listening.json','listening-preparation.json','listening-http-verification.json','browser-verification.json',
                 'confirmation-tests.log','RESULTS.md']:
        shutil.copy2(HERE/file,evidence/file)
    bound={'schema':'hearlo-guarded-continuity-listening-binding-v1','experiment':str(HERE.relative_to(ROOT)),
        'source_sha256':manifest['source_zip_sha256'],'label_manifest_sha256':c.sha(dataset/'manifests/boundary-priority-v1.json'),
        'training_result_sha256':c.sha(PHASE/'training-result.json'),'entry_head_npz_sha256':runtime['old_head_sha256'],
        'continuation_head_npz_sha256':runtime['continuation_head_sha256'],'deployed_two_head_onnx_sha256':runtime['head_sha256'],
        'package_sha256':c.sha(HERE/'full-listening.json'),'audio_sha256':{k:v['sha256'] for k,v in manifest['audio'].items()},
        'native_trace_sha256':manifest['native_trace_sha256'],'native_gain_sha256':manifest['native_gain_sha256'],
        'evidence_dir':'evidence/guarded-continuity-v1','feedback_pending':True,'training_used_source':True,
        'independent_blind_evaluation':False,'posthoc_architecture':True,'limited_audition_gate_passed':True,
        'single_head_dev_gate_passed':False,'unseen_phase_boundary_gate_passed':False,'quality_accepted':False,
        'source_files_sha256':{p.name:c.sha(p) for p in HERE.iterdir() if p.suffix in ('.py','.cpp','.hpp','.mm','.html')}}
    (dataset/'manifests/guarded-continuity-listening-v1.json').write_text(json.dumps(bound,ensure_ascii=False,indent=2)+'\n')
    catalog=c.read(dataset/'catalog.json');catalog['guarded_continuity_listening_manifest']='manifests/guarded-continuity-listening-v1.json'
    (dataset/'catalog.json').write_text(json.dumps(catalog,ensure_ascii=False,indent=2)+'\n')
    p=ROOT/'datasets/2026-11-10-single-head-v1/training-runs.json';d=c.read(p)
    d['runs'].append({'experiment':str(HERE.relative_to(ROOT)),'new_training':False,'head_composition':'old strict entry plus adapted adjacent continuation','deployed_action_heads':2,
        'entry_head_sha256':runtime['old_head_sha256'],'continuation_head_sha256':runtime['continuation_head_sha256'],
        'onnx_sha256':runtime['head_sha256'],'posthoc_architecture':True,'Dev_is_independent':False,
        'limited_audition_gate_passed':True,'unseen_phase_boundary_gate_passed':False,'native_deployment_verified':True,
        'product_changed':False,'quality_accepted':False})
    p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
    status='2026-11-13 连续性试听候选完成：新单头因Dev新增正常60ms及另一起点尾部60ms扩张停止直接替换；受限双头组合由旧头严格进入、新头只辅助相接维持，共用原F32 Metal骨干。281 Train＋50已曝光Dev及旧会议无新增已知KEEP/protected接触；完整115.86秒GPU重放5793/5793，三处实际≥6dB覆盖89.00/96.81/68.93%→96.91/97.41/97.38%，短恢复21→10；P95 25.384ms，100ms源缓冲/120ms数字延迟保持，非物理验收。55流42251查询与原生457区间、逐样本增益/音频及浏览器保存检查通过。试听 http://127.0.0.1:57165/ （A原声/B刚听过的版本/C新组合）；另一起点60ms尾部失败、原边界门失败及本录音参与训练保持，尚未质量通过或更换Build22。先等听感，收益成立后接实机播放线程/回归，不自动追加训练。报告 `build/research/qwen-guarded-continuity-v1/RESULTS.md`。以下为历史记录。'
    for name in ['README.md','docs/v0.2/STAGE2_TODO.md','docs/v0.2/MODEL_EXPERIMENT_PLAN.md','docs/v0.2/ISSUES.md']:
        path=ROOT/name;text=path.read_text();first,rest=text.split('\n',1);path.write_text(first+'\n\n'+status+'\n'+rest)
    path=dataset/'README.md';text=path.read_text();first,rest=text.split('\n',1)
    path.write_text(first+'\n\n2026-11-13 新增 `manifests/guarded-continuity-listening-v1.json` 与 `evidence/guarded-continuity-v1/`：三个人工区间用于一次多起点适配；单头Dev/起点检查失败，受限双头完整试听通过。标签不变，未标仍未知，另有80ms新增预测需听感核对；训练用途和非独立评价属性保持。试听 http://127.0.0.1:57165/ ，反馈待保存。\n'+rest)
    print('Evidence, current status, and training bindings saved',flush=True)

if __name__=='__main__':main()
