from pathlib import Path
import json

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
delivery=json.loads((HERE/'delivery.json').read_text());assert delivery['passed']
gain=json.loads((HERE/'gain-verification.json').read_text());assert gain['passed']
native=gain['native_product']
policy=json.loads((HERE/'native-policy-verification.json').read_text());assert policy['passed']
scope=json.loads((HERE/'scope.json').read_text())
scope.update(status='signed and packaged; engineering checks passed; not installed automatically',delivery='delivery.json')
(HERE/'scope.json').write_text(json.dumps(scope,ensure_ascii=False,indent=2)+'\n')
text=f'''# Build21：连续确认与静音短过渡

2026-11-11，已签名打包并完成工程核验，未自动安装。用户保存的B/C反馈为“残留或断续减轻、未察觉正常词受影响”；保留该规则和此前改善破音的3ms静音过渡，不把这次局部反馈当成全场质量验收。

## 交付与行为

安装入口：`{delivery['file']}`，{delivery['bytes']:,}字节（{delivery['bytes']/1024**2:.2f}MiB），实体位于Inbox。

SHA256：`{delivery['sha256']}`。主App/后台/XPC均Build21，命名空间`com.gravtice.hearlo`，当前团队`2DD2PWDD7Y`，arm64/macOS14.2+；工程试用未公证。

- 千问仍严格要求三个20ms格通过来开始处理；已有接受范围与下一组目标格相接或重叠时，允许前两个目标格通过就继续。断开后重新严格进入；不盲目补空隙、不降低阈值、不增加未来等待。这一确认规则用于千问轻柔/强力/静音。
- 两个模型的静音改为范围内各3ms幅度短过渡，中间增益0，保留时长。很短的区间不保证完全无声。轻柔/强力的渐变参数保持原样。
- 沿用Build17单动作头；模型全部资源与Build20逐SHA相同，未训练，没有转录文字。千问音频编码器继续GGML/Metal F32，动作头ONNX CPU。源缓冲100ms不变。
- 沿用Build19第二次录音异步准备修复和全段保留。采样时间轴补充实际`attack_frames48`，静音为`gain_curve=amplitude`、`requested_gain=0`、attack/release各144帧；元数据记录确认规则及3ms过渡。旧instant字段保留用于历史回放。

## 反馈与质量边界

真实反馈SHA `af5b86cb2deebe8fb74ac0c4d82998f7b0fac12751157355002d9c9b72bb9aee`；原声和B/C摘要核验后归档在`datasets/2026-11-11-b20-v1/manifests/continuation-listening-v1.json`。用户保存位置约96.99秒，不据此推断逐段完整听过或全场零误伤。

研究候选沿用一次固定规则：旧50Dev未新增已知KEEP接触，原20/24过半覆盖目标保持；旧97.3秒训练会议16/16保持。这些是曝光回归、忽略计算耗时，不能作为独立准确率。

新会议已确认的三处目标中，同实际到达重放的≥6dB覆盖依次80.15%→80.26%、91.87%→94.28%、81.98%→85.78%。第一处开头没有补回；第二处原约110ms尾部超出仍在；第一/三处候选尾部额外40/20ms已包含在这次试听中。新会议未审部分仍未知，没有整场召回率。

原B20长流状态的全场重建仍多2条候选，原失败记录保留；三个人审窗口162条候选精确对应。此次产品规则与该冻结本地重放的对应通过，不等于把原异机长流全场复现失败改写成成功。详见`build/research/b20-frame-diagnosis-v1/RESULTS.md`。

## 工程验证

- 完整51项CTest通过，含严格进入/相邻维持/断开重入/流重置、回调分块不变、两模型各档位、采样字段与第二次录音慢存储回归；AudioCore、DetectorPipeline、EffectSample、QwenConfirmation共4项ASan/UBSan通过。
- 52条缓存流、24,955条逐格记录：原生确认与试听Python规则逐条一致。实际GPU在同一冻结相位输入上的{policy['rows']:,}条查询，接受/拒绝与区间全部一致，最大有效分数误差{policy['maximum_probability_error']:.3g}。
- 固定命令与到达：完整115.86秒（5,561,280帧）原声经Build21播放策略处理，与已试听C版逐采样一致；接受范围外变动0。两模型×轻柔/强力四组同命令包络与Build20逐采样相同；千问实际命中范围会因本次确认变化而变化。
- 签名后包内XPC/GGML Metal完整源音频冷启动回放：{native['completed']}/{native['requests']}请求完成，{native['commands']}条播放命令，原生捕获增益与同命令/到达CAPI回放逐采样相同，范围外变动0；无请求失败/超时、分析丢弃/跳帧、映射失败、过期或拒绝。这里是工程完整链路验证，冷启动相位不同，不直接拿其命中数评判三处标注质量。
- 本次本机请求往返P95 {native['request_round_trip_p95_ms']:.3f}ms，回压暂停{native['backpressure_pauses']}次、静音暂停{native['silence_pauses']}次。测试输出固定延迟{native['fixed_output_delay_frames48']/48:.0f}ms（100ms源缓冲＋20ms回调），不是物理端到端延迟，也不是另一台Mac性能承诺。
- 当前团队严格签名、全部模型资源/架构、DMG只读挂载及所有App文件比对通过。无会议音频或训练缓存打入安装包。本轮没有硬件采音、云端调用或自动安装；未重新测量AirPods物理输出或完整会议稳定性。

证据：`tests.log`、`sanitize.log`、`policy-parity.json`、`native-policy-verification.json`、`gain-verification.json`、`native-replay/`、`source-files.json`、`delivery.json`。

## 试用与下一步

完全退出旧版及后台，再覆盖安装，选择“千问GPU（实验）＋静音”。准备完成后试听；需要问题记录时，在播放/会议前开启诊断录音，结束后停止并导出。

这版交付已确认的小幅改善。下一项只针对第一处早段目标分数不足，准备现有单动作头的新旧标签联合适配；保留未知范围，不扩成整场负例，先检查旧KEEP与原目标保持。当前未启动新训练，不更换骨干或重复扫描已失败配置。
'''
(HERE/'RESULTS.md').write_text(text)
summary=f"2026-11-11 Build21已交付：真实B/C反馈为残留/断续减轻、未察觉正常词受影响。千问接入严格三格进入、相接两格维持；两模型静音接入范围内3ms短过渡，轻柔/强力原渐变保持，模型/阈值/100ms源缓冲不变。51项CTest、4项ASan/UBSan、24,955缓存格与5,869实际GPU查询核对通过，115.86秒固定命令音频与试听C逐采样一致。签名后完整GPU链路{native['completed']}/{native['requests']}完成，无超时/分析丢弃/过期，往返P95 {native['request_round_trip_p95_ms']:.3f}ms（非物理延迟），当前团队签名和只读DMG核验通过。安装入口 `{delivery['file']}`，报告 `build/reports/continuous-mute-build21-v1/RESULTS.md`。第一处开头、部分内部空隙及尾部误差仍在，不宣称全场准确；下一步定向适配现有单头，当前未重训。以下为历史记录。"
for relative in ('README.md','docs/v0.2/STAGE2_TODO.md'):
    path=ROOT/relative
    parts=path.read_text().split('\n\n',2)
    assert parts[1].startswith('2026-11-11 ')
    path.write_text(parts[0]+'\n\n'+summary+'\n\n'+parts[2])
print('Final report and current progress updated.',flush=True)
