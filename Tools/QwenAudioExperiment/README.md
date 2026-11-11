# Qwen Audio 单模型效果实验

随后针对覆盖不足完成[现成ForcedAligner定位单因素对照](../../build/research/qwen-audio31-alignment-v1/RESULTS.md)：175句精确重建确认99词无拆分漏收；复用本轮Streaming文字与已缓存原权重，66次对齐调用，同85目标有效37/85但正常词4.517秒/不确定2.435秒受压，较原定位保护更差，停止组合。没有新ASR请求或训练；三项区间测试、CPU/MPS及85事件核验通过，不代表质量/实时通过。下述冻结历史入口未改，新研究脚本及结果位于独立目录。

2026-10-21完成[Streaming完整会议补测](../../build/research/qwen-audio31-continuous-v1/RESULTS.md)：原85长目标离线25/85、正常词3.803秒受压，实际100ms稳定/中间回放均0/85。最终`eraser`内部`er`被误收；已有`whole_word_sentence`检查应用到最终/稳定路径后的独立诊断仍25/85、正常词3.731秒，原冻结结果/映射失败保留。未来诊断须在三路径都检查整词，`fixed=true`不保证完整词。本轮脚本隔离于研究目录，不改下述冻结脚本或产品；28项目录测试及4项本轮检查通过。短片段10/17、零正常词衰减仍是历史局部结果，不能推广到整场。

一个固定提示词、一个型号、一次完整上下文的自动决策实验。使用
`qwen-audio-3.1-realtime-plus`，不把成绩归给 ASR-Next / Jev。
只上传公开研究片段，模型返回候选用法和区间；不读取系统音频，不接入产品播放。

2026-10-18 已完成北京地域 39 次真实调用与原生增益评估，当前方案未改善效果。
完整数据、耗时和限制见[实测结果](../../build/research/qwen-audio31-realtime-v3/RESULTS.md)。

同日完成 [ASR Flash / Message / Streaming 补测](ASR_SUITE.md)：四配置共 156 次请求，
153 次成功、3 次输入级失败。Streaming 的英文离线保护覆盖 10/17、正常词衰减零；
按真实到达时间回放稳定/中间结果均未产生处理，不能直接接入实时播放。
完整目录测试现为 21 项通过；Next/Jev 仍待入口。

2026-10-21 新增[Qwen3.8-Omni-Flash原接口对照](../../build/research/qwen38-omni-flash-v1/RESULTS.md)：
同一提示/37段及两项控制，39次完成，英文有效5/17、正常词≥6dB衰减1.468375秒，
静音幻检和重复不一致，当前配置停止。请求P95 19.201秒不是物理延迟；未训练或
接入产品。新增`omni_flash.py`和`audit_omni_flash.py`，目录测试现为28项通过；
39段原生PCM/同一17个事件独立核验通过。原研究协议与失败记录均保留。

随后完成 [Next/Jev 专项入口尝试](../../build/research/qwen-audio-next-jev-access-v1/RESULTS.md)：
`probe_next_jev.py` 固定一次 Flash 对照和三个未确认标识的北京请求，对照成功，
其余均返回 `Model not exist.`。这是特定接口的接入诊断，未运行到 Next/Jev 质量评估。
模型页、预览入口、公开代码及社区同名权重的身份核查也已保存。

## 运行

在项目根目录，用已有 Python 3.12 环境：

```sh
uv pip install --python .venv/bin/python -r Tools/QwenAudioExperiment/requirements.txt
.venv/bin/python -m unittest discover -s Tools/QwenAudioExperiment -p 'test_*.py' -v
.venv/bin/python Tools/QwenAudioExperiment/experiment.py prepare
.venv/bin/python Tools/QwenAudioExperiment/experiment.py run --region beijing
```

`run` 从环境变量 `ALIYUN_API_KEY` 读取凭据，不接受命令行密钥。
需要工作空间专属域名时增加 `--workspace 工作空间ID`，或设置
`DASHSCOPE_WORKSPACE_ID`。新加坡使用 `--region singapore` 和对应地域凭据。
不在文档、实验输出或聊天中记录密钥。

默认输出为 `build/research/qwen-audio31-realtime-v3/`。`prepare` 校验全部源音频、
冻结代码/依赖/提示词摘要并验证原生增益和原声逐样本一致性；不联网。
已存在的实验目录不会覆盖。明确需要新一轮时，两个命令都用同一个新的
`--output` 目录；不能用重跑替换原来的失败。

`run` 最多调用 39 个独立会话，无自动重试；包括 37 段原有片段、2 秒合成静音和
首段英文的一次预定重复。串行发送，关闭轮次检测，手动提交音频，只要求文字输出。
这是会产生服务费用的云端研究调用；没有新增模型权重下载。
每段连接超时 15 秒、任务截止 60 秒，生成文本最多接收 16,384 字符。
接口文档未列输出 token 上限参数，因此没有伪造服务端 token 或费用硬上限。

连接、模型、配置或响应失败会停止后续请求并保留已收到的事件；不完整或无效计划
以退出码 2 结束。若进程被中断、尚未生成汇总，可执行 `evaluate` 读取已有结果：

```sh
.venv/bin/python Tools/QwenAudioExperiment/experiment.py evaluate
```

评估输出同样不覆盖；已生成汇总时直接读取 `summary.json`。
v1 保留首次 SOCKS 依赖缺失；v2 保留北京服务省略空 `turn_detection` 字段导致的
配置校验失败，二者均未发送音频。v3 接受该空值省略，仍检查提交确认及禁止提前
自动回复；提示词、片段和处理规则没有因观察效果而调整。

## 输入与输出

复用 `build/research/qwen3-omni-mlx-v1/transcript-generalization-v1/cohort.json`：
18 段 AMI 英文、19 段 AliMeeting 中文，合计 195.4283125 秒。
模型只接收原声、固定任务指令和片段时长，公开转录/词边界只用于预测之后的计分。

- AMI：AMI Consortium，CC BY 4.0；派生音频保留署名。
- AliMeeting：Alibaba Group，CC BY-SA 4.0；派生音频保留署名及相同许可。
- 控制静音由脚本合成，重复片段不重复计入效果分母。

严格输出结构：

```json
{"events":[{"start_s":0.2,"end_s":0.6,"token":"um","decision":"weaken"}]}
```

`decision` 仅允许 `weaken / keep / uncertain`。仅 `er / erm / uh / um / 呃 / 额`
可减弱，延续既有默认目标集合；不扩展成全部话语词。边界非有限、越界、空区间、
非法字段或不允许的减弱目标使整段计划失效并保留原声，单独计失败。
减弱区间只要与一个保留/不确定区间重叠，就整段否决；不以置信度网格挑选结果。

复用 `build/research/qwen3-gain-replay-v1/replay.py` 的原生 C++ 增益执行器和
`score.py` 的公开标签评估，只测固定 -18dB。非目标样本必须逐样本一致。
只为实际改变的片段写 WAV；不复制源音频、不保存额外大缓存。

输出包括协议摘要、逐次原始服务事件/文字/分段耗时、结构校验与否决结果、
正常和不确定语音衰减、17 个英文长目标的覆盖及邻域保护。
`summary.json` 同时列出失败/缺失数，不能将失败后的原声旁路解释为模型零误伤。
每个 WAV 的原许可和署名记录在对应汇总条目。

## 解释边界

已见的精选短片段不是盲测。英文词标签未声学复核，中文没有已核验填充音边界，
因此不输出中文准确率或每小时误伤率。正常词重叠是信号诊断，不等于人工听感结论。
`quality_gate_passed`、`latency_gate_passed` 保持未判定，产品模型保持禁用。

模型看完完整片段才给计划。原生回放为了检查声音变化，提前发布已知计划的前缀；
这是离线质量实验，不代表 100ms 缓冲内拿到了决策。`response_s` 从手动请求到
回复完成，`total_s` 还包含建连/上传；两者都不是物理音频延迟。
先判断实际质量收益，再决定是否值得做历史前缀及本地效率实验。

接口依据（2026-10-18 核对）：
[WebSocket 连接](https://www.alibabacloud.com/help/en/model-studio/fun-audiochat-realtime-websocket-api)、
[客户端事件](https://www.alibabacloud.com/help/en/model-studio/fun-audiochat-client-events)、
[服务端事件](https://www.alibabacloud.com/help/en/model-studio/qwen-audio-realtime-server-events)。
