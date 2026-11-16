# Build23 双动作头连续处理试用包（2026-11-13）

交付 `dist/Hearlo-0.2.0-Dual-Model-GPU-Trial-b23-Gravtice.dmg`，SHA256 `b002767fccbfe74698b989ce6829717dcf3f90d40bb2259eccb61696da956669`。当前Developer ID团队2DD2PWDD7Y，主应用com.gravtice.hearlo，arm64，macOS14.2+。未公证、不自动安装。

采用用户已试听的固定双动作头ONNX 55cd44aa75a358c002bfe4c4fb437dd77c878014c638a1bf82c723900e4df348：原44f7285确认进入，新c094dc6只辅助相接维持，一个共享F32 Metal骨干，无额外训练或阈值调整。两头逻辑已进入产品QwenDetector；错误的单头文件会明确拒绝加载。模型载荷与试听相同，发版元数据补明确两份训练结果SHA。轻量模型、GPU编码器、前端资源与Build22逐SHA相同。

PlaybackFeed拆出prepare/render：先归一化实际输入并提交分析，再渲染；准备重复调用不重复提交、不提前提交DSP，保持样本顺序和源时钟。PlaybackWorker在既有回调半周期提交，20ms回调等待10ms，所有分析路由均如此；无分析的路由保持立即提交。期限仍是原回调host time＋回调周期；时间不足明确失败，不扩队列。停止可打断等待，workgroup在原线程平衡退出。

100ms源缓冲、原一块输出预填、20ms回调下120ms固定数字延迟保持；其他采样率仍走原转换，不能据此宣称物理150ms达标。静音仍为区间内3ms进入／恢复；非静音幅度与包络保持。新增诊断render_delay_us、render_margin_min_us、render_work_max_us；采样清单注明双头确认和播放调度策略。

## 验证

- 51项工程CTest全部通过，包含6种设备采样率×workgroup开关×有无分析的真实播放线程，原旁路／旧配置撤销、效果采样及故障恢复检查。
- 5项ASan/UBSan检查通过：audio-core、playback-detection、effect-sample、qwen-confirmation、detector-pipeline。双头4096种相邻组合、进入／间隔／reset及分析后渲染前的回复处理均通过。
- 签名后实际PlaybackWorker＋XPC完整115.86秒回放：5793/5793请求，457有序区间与试听完全一致；无超时、分析丢帧、过期、拒绝或渲染期限错过。约111秒发生1次回压旁路并自动恢复，该段8个回复没有候选；实际增益仍与全部有序命令逐采样一致。本轮没有重跑筛选结果，原始trace及backpressure-audit.json保留。初稿校验脚本曾额外要求零回压（未写入预注册protocol），已保留为verify_native_initial.py；最终校验明确核对这次恢复及无遗漏，不宣称零回压。
- 调用往返P95 25.889ms；最小渲染余量9.940ms，最大渲染工作0.035ms。单次软件测量，不是物理延迟或所有Mac性能保证。
- 实际增益与当前原生C API逐采样相同，同一到达时序与Build22包络也完全相同，预测区间外增益不变；源帧数和正常PCM逐样本保持。
- 三处已标目标实际≥6dB覆盖：96.91% / 96.81% / 96.79%。只是本样本局部覆盖，不是全场准确率。
- 嵌套签名、全部bundle构建号23、两头模型SHA、arm64及只读DMG挂载核验通过；盘内文件逐SHA等于构建产物，没有音频／训练缓存。

## 保留的限制

该会议参与训练；Dev已曝光。原单头直接替换因60ms正常命中失败、另一起点60ms未知尾部扩张失败继续保留。用户最新试听为残留差不多、未察觉正常词影响、过渡自然；不能据此声明漏检或震音全部解决。当前是工程试用；真实飞书／AirPods设备、跨会议效果、持续稳定性和物理端到端延迟仍待试用验证，本轮未使用硬件采集。

参数入口config/processing-profiles.json的delivered_profile现指向build23；Build22和两份试听候选保持历史原值。脚本依次为build.py、tests.py、sanitize.py、sign.py、run_native.py、verify_native.py、package.py、verify_delivery.py、finalize.py。大文件在Inbox，通过仓库dist入口访问。
