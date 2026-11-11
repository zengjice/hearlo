# Qwen Audio 3.1 剩余 ASR 分支补测

2026-10-18 已完成四配置 156 次请求，153 次成功、3 次输入级失败，21 项测试通过。
Streaming 英文离线保护覆盖 10/17、正常词衰减零；真实到达时间的稳定/中间结果
回放均零处理。见[完整结果](../../build/research/qwen-audio31-asr-completed-v1/RESULTS.md)。

使用已授权的北京地域 `ALIYUN_API_KEY`。沿用 Realtime 实验的 37 个公开片段、
2 秒静音和一个预定重复，输入内容、许可和摘要不变，不增加热词或公开参考提示。

四组固定配置：

| 配置 | 模型 | 输入/控制 |
|---|---|---|
| flash | qwen-audio-3.1-asr-flash | 整段 WAV，官方默认参数 |
| message | qwen-audio-3.1-asr-flash-message | 真实 20ms PCM，开中间结果、关文字润色 |
| message-polished | qwen-audio-3.1-asr-flash-message | 同上，开文字润色 |
| streaming | qwen-audio-3.1-asr-flash-streaming | 真实 20ms PCM，其余默认 |

固定每组 39 次，最多 156 次，不自动重试。中文没有可靠填充音边界，不输出中文
准确率；重复和静音不进入质量分母。普通 ASR 不提供完整的语义处理决定，词表
匹配只是诊断，用来区分识别保留、边界和到达时间问题。

## 复现

沿用本目录 `requirements.txt`，无需新增依赖或下载权重。在项目根目录运行：

```sh
.venv/bin/python -m unittest discover -s Tools/QwenAudioExperiment -p 'test_asr_suite.py' -v
.venv/bin/python Tools/QwenAudioExperiment/asr_suite.py prepare
.venv/bin/python Tools/QwenAudioExperiment/asr_suite.py run
```

默认结果为 `build/research/qwen-audio31-asr-suite-v1`，已有目录不会覆盖。
需要明确的新一轮时，两个命令指定相同的新 `--output`。工具只接受现有源协议；
源音频、依赖或代码摘要变化会拒绝执行。`evaluate` 用于进程中断后尚未产生汇总
的目录，不覆盖已生成的评分。

原始批次在任一请求失败后停止该配置、继续其他配置。如果失败确认为输入级的
`ASR_RESPONSE_HAVE_NO_WORDS`，已有结果全部保留，可以仅补发尚未提交的片段：

```sh
.venv/bin/python -m unittest discover -s Tools/QwenAudioExperiment -p 'test_finish_asr_suite.py' -v
.venv/bin/python Tools/QwenAudioExperiment/finish_asr_suite.py
```

该补齐命令只用于默认这次批次，须等原批次结束；在首个新请求前记录待补清单，
遇到其他配置/鉴权/传输错误立即停止。它不重试已失败的片段，不覆盖原始评分。
完成后的评分写到 `build/research/qwen-audio31-asr-completed-v1`，原始响应使用
符号链接引用。原始输入级错误仍在失败数中，不能按空转录当成功。

已完成批次的逐块时序、词界、音频及中间结果诊断：

```sh
.venv/bin/python Tools/QwenAudioExperiment/audit_asr_suite.py
```

该命令写入 `audit.json` 及有改变时的 `provisional-audio/`，不覆盖已有产物。
首次核验的子词拒绝记录保留；中间结果诊断随后加入完整词检查，没有重发模型请求。

## 计时和评价

- 服务确认 `task-started` 后才开始模拟采集时钟；每个 20ms 音频块的最后一个
  样本应当已采集到才发送。逐块保存实际发送时刻、计划时刻、累计样本数。
- 同线程持续接收结果并记录时刻，发送 EOF 后才收到的响应标记为 `after_finish`。
  不补未来静音。词文本/时间的初次出现、中间结果和最终结果分开记录。
- 只有已稳定的词（`fixed=true` 或句末最终结果）、已经发送的区间、EOF 前收到
  的结果可以形成流式诊断动作。晚到动作按真实接收时间送入 100ms 原生缓冲。
  后续识别修订不会追溯抹掉此前已经产生的动作。
- 补充诊断也回放未稳定中间结果，仍使用真实接收时刻、完整词、已采集区间及原生
  100ms 缓冲。它排除子词，不按公开参考补全边界或向未来延长，不是预注册主评分。
  另记录参考目标在首次线索时理论上剩余多少；该理想机会不能计作模型覆盖。
- 最终词时间戳另做离线已知计划的增益诊断：目标词 `er/erm/uh/um/呃/额`，
  固定 -18dB，复用原生执行器与原英文公开标签评分。它不是语义安全判据。
- Flash 的 `paced_stable` 为整段接口的原声旁路控制，没有测其流式能力；报告中
  应写“不适用”，不能把它与两个流式分支的实测零覆盖混为同一指标。
- 零误伤必须和覆盖、缺失、错误数一起读；文字润色删除目标字样不能直接变成
  音频编辑区间。词时间戳有子词粒度，统计时另检查英文目标是否落在普通词内部。

这是小样本、已见公开材料的工程诊断，没有人工盲听、中文真值或物理音频延迟。
产生的 WAV 保持原许可与署名（AMI：CC BY 4.0；AliMeeting：CC BY-SA 4.0），
逐文件写入汇总。正式播放与模型开关不受本工具控制。

## 接口依据

2026-10-18 核对官方文档：
[Flash](https://www.alibabacloud.com/help/en/model-studio/fun-asr-flash-recorded-speech-recognition-http-api)、
[Message 客户端](https://www.alibabacloud.com/help/en/model-studio/qwen-asr-message-client-events)、
[Message 服务端](https://www.alibabacloud.com/help/en/model-studio/qwen-asr-message-server-events)、
[Streaming 客户端](https://www.alibabacloud.com/help/en/model-studio/qwen-audio-asr-streaming-client-events)、
[Streaming 服务端](https://www.alibabacloud.com/help/en/model-studio/qwen-audio-asr-streaming-server-events)。

Next/Jev 的官方项目页、论文、服务目录、北京兼容模型目录和 Qwen 官方模型库查询
单独记录在原批次 `availability.json`。兼容目录并非语音接口全集；未发现条目不
能证明永久不可用，也没有以猜测的 model ID 发起推理。
