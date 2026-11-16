from pathlib import Path
import copy,hashlib,json
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    delivered=read(HERE/'delivery.json');native=read(HERE/'native-verification.json')
    assert delivered['passed'] and native['passed']
    registry=read(ROOT/'config/processing-profiles.json')
    assert 'build23' not in registry['profiles']
    profile=copy.deepcopy(registry['profiles']['guarded-continuity-v1'])
    profile.update(status='delivered_trial',build_number=23,model_directory='build/models/qwen-guarded-continuity-b23',
        report=str((HERE/'RESULTS.md').relative_to(ROOT)),installer={'path':delivered['file'],'sha256':delivered['sha256']})
    profile.pop('listening_url',None)
    profile['timing']['hardware_worker_integrated']=True
    profile['timing']['render_defer_policy']='half of actual callback period on analysis routes; zero on routes without analysis'
    registry['profiles']['build23']=profile;registry['delivered_profile']='build23'
    registry['runtime_sources']['playback_schedule']='Tools/AudioProbe/PlaybackWorker.cpp'
    source_files=[*registry['delivered_source_sha256'],'AudioCore/include/hearlo/PlaybackFeed.hpp','Tools/AudioProbe/PlaybackWorker.cpp','Tools/AudioProbe/PlaybackWorker.hpp']
    registry['delivered_source_sha256']={p:sha(ROOT/p) for p in source_files}
    (ROOT/'config/processing-profiles.json').write_text(json.dumps(registry,ensure_ascii=False,indent=2)+'\n')
    (HERE/'source-files.json').write_text(json.dumps(registry['delivered_source_sha256'],indent=2)+'\n')
    report=f'''# Build23 双动作头连续处理试用包（2026-11-13）

交付 `{delivered['file']}`，SHA256 `{delivered['sha256']}`。当前Developer ID团队2DD2PWDD7Y，主应用com.gravtice.hearlo，arm64，macOS14.2+。未公证、不自动安装。

采用用户已试听的固定双动作头ONNX 55cd44aa75a358c002bfe4c4fb437dd77c878014c638a1bf82c723900e4df348：原44f7285确认进入，新c094dc6只辅助相接维持，一个共享F32 Metal骨干，无额外训练或阈值调整。两头逻辑已进入产品QwenDetector；错误的单头文件会明确拒绝加载。模型载荷与试听相同，发版元数据补明确两份训练结果SHA。轻量模型、GPU编码器、前端资源与Build22逐SHA相同。

PlaybackFeed拆出prepare/render：先归一化实际输入并提交分析，再渲染；准备重复调用不重复提交、不提前提交DSP，保持样本顺序和源时钟。PlaybackWorker在既有回调半周期提交，20ms回调等待10ms，所有分析路由均如此；无分析的路由保持立即提交。期限仍是原回调host time＋回调周期；时间不足明确失败，不扩队列。停止可打断等待，workgroup在原线程平衡退出。

100ms源缓冲、原一块输出预填、20ms回调下120ms固定数字延迟保持；其他采样率仍走原转换，不能据此宣称物理150ms达标。静音仍为区间内3ms进入／恢复；非静音幅度与包络保持。新增诊断render_delay_us、render_margin_min_us、render_work_max_us；采样清单注明双头确认和播放调度策略。

## 验证

- 51项工程CTest全部通过，包含6种设备采样率×workgroup开关×有无分析的真实播放线程，原旁路／旧配置撤销、效果采样及故障恢复检查。
- 5项ASan/UBSan检查通过：audio-core、playback-detection、effect-sample、qwen-confirmation、detector-pipeline。双头4096种相邻组合、进入／间隔／reset及分析后渲染前的回复处理均通过。
- 签名后实际PlaybackWorker＋XPC完整115.86秒回放：{native['requests']}/{native['requests']}请求，{native['commands']}有序区间与试听完全一致；无超时、分析丢帧、过期、拒绝或渲染期限错过。约111秒发生1次回压旁路并自动恢复，该段8个回复没有候选；实际增益仍与全部有序命令逐采样一致。本轮没有重跑筛选结果，原始trace及backpressure-audit.json保留。初稿校验脚本曾额外要求零回压（未写入预注册protocol），已保留为verify_native_initial.py；最终校验明确核对这次恢复及无遗漏，不宣称零回压。
- 调用往返P95 {native['request_round_trip_p95_ms']:.3f}ms；最小渲染余量{native['render_margin_min_ms']:.3f}ms，最大渲染工作{native['render_work_max_ms']:.3f}ms。单次软件测量，不是物理延迟或所有Mac性能保证。
- 实际增益与当前原生C API逐采样相同，同一到达时序与Build22包络也完全相同，预测区间外增益不变；源帧数和正常PCM逐样本保持。
- 三处已标目标实际≥6dB覆盖：{' / '.join(f"{r['full_6db_coverage']*100:.2f}%" for r in native['target_rows'])}。只是本样本局部覆盖，不是全场准确率。
- 嵌套签名、全部bundle构建号23、两头模型SHA、arm64及只读DMG挂载核验通过；盘内文件逐SHA等于构建产物，没有音频／训练缓存。

## 保留的限制

该会议参与训练；Dev已曝光。原单头直接替换因60ms正常命中失败、另一起点60ms未知尾部扩张失败继续保留。用户最新试听为残留差不多、未察觉正常词影响、过渡自然；不能据此声明漏检或震音全部解决。当前是工程试用；真实飞书／AirPods设备、跨会议效果、持续稳定性和物理端到端延迟仍待试用验证，本轮未使用硬件采集。

参数入口config/processing-profiles.json的delivered_profile现指向build23；Build22和两份试听候选保持历史原值。脚本依次为build.py、tests.py、sanitize.py、sign.py、run_native.py、verify_native.py、package.py、verify_delivery.py、finalize.py。大文件在Inbox，通过仓库dist入口访问。
'''
    (HERE/'RESULTS.md').write_text(report)
    status=f"2026-11-13 Build23已交付：固定双动作头（旧头进入、新头辅助相接维持）及分析先行/半周期渲染接入实际PlaybackWorker，共用原GPU骨干；100ms源缓冲/20ms回调时120ms数字延迟/3ms静音边缘保持。51项工程与5项ASan/UBSan、签名GPU全长5793/5793请求、457有序区间与试听一致，原生增益和只读DMG核验通过；往返P95 {native['request_round_trip_p95_ms']:.3f}ms。无训练/阈值扫描，原失败和物理/质量未验收保持。包 `{delivered['file']}`；参数登记已区分Build23/Build22/试听候选，报告 `build/reports/guarded-continuity-build23-v1/RESULTS.md`。下一步使用千问GPU＋静音试用并导出诊断/采样，不自动开启新的训练。以下为历史记录。"
    for name in ['README.md','docs/v0.2/STAGE2_TODO.md','docs/v0.2/MODEL_EXPERIMENT_PLAN.md','docs/v0.2/ISSUES.md']:
        p=ROOT/name;s=p.read_text();first,rest=s.split('\n',1);p.write_text(first+'\n\n'+status+'\n'+rest)
    p=ROOT/'docs/v0.2/PROCESSING_PROFILES.md';s=p.read_text();first,rest=s.split('\n',1)
    summary='当前已交付版本为 **Build23**（登记ID `build23`）：采用下表“最新连续性候选”的双头权重和规则，并已将分析先行／半周期渲染接入实际播放线程。Build22继续保留为历史单头版本。当前安装包与两个试听页面是不同交付物；试听指针保留以便复核。\n\n所有4个profile仍 `quality_accepted=false`；软件工程检查通过不等于物理延迟或泛化效果验收。\n\n以下是Build23接线前的来源对照：'
    s=first+'\n\n'+summary+'\n'+rest
    s=s.replace('当前三个profile均 `quality_accepted=false`。','当前四个profile均 `quality_accepted=false`。')
    p.write_text(s)
    dataset=ROOT/'datasets/2026-11-11-b20-v1';binding={'schema':'hearlo-build23-release-binding-v1','build':23,'model_onnx_sha256':profile['model_files_sha256']['qwen-head.onnx'],'installer_sha256':delivered['sha256'],'report':str((HERE/'RESULTS.md').relative_to(ROOT)),'native_verification_sha256':sha(HERE/'native-verification.json'),'source_used_in_training':True,'independent_blind_evaluation':False,'quality_accepted':False}
    (dataset/'manifests/build23-release.json').write_text(json.dumps(binding,indent=2)+'\n')
    print('Build23 documentation and profile lock updated',flush=True)
if __name__=='__main__':main()
