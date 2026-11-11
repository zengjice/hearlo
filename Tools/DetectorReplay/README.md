# S1 公开资源流式基线

2026-11-04 邻接过渡真实反馈已收：A自然有效、正常词无影响，B影响正常词，停止B。无需重填旧页；A连续包络已打包为Build8，详见 [交付与剩余问题](../../build/reports/continuous-envelope-build8-20261104/RESULTS.md)。

2026-11-04 强度真实反馈已导入：完整主审区间9dB自然有效，18dB慢淡变仍突兀。新的同模型命令邻接过渡页为 `http://127.0.0.1:57138/context.html`（`--port 57138`）：比较9dB核心与另加≤3dB浅过渡，直接写入 `context-*.json`；12项HTTP及浏览器解码/草稿/保存通过。实际向前扩展为0，末尾60ms恢复；回放原型尚未接入产品。见 [结果与限制](../../build/review/context-transition-v1/RESULTS.md)。

2026-11-04 完整区间对照收到真实反馈：仍明显突兀、未察觉正常词受损。新的两个固定对照位于 `http://127.0.0.1:57136/factors.html`（服务参数 `--port 57136`）：同一主审区间只改弱化深度或淡变时间。页面分别记录突兀、弱化效用、正常词影响，直接保存到 `factors-*.json`；11项HTTP及CtrlX解码/草稿/提交检查通过。更慢版本仅作诊断，60ms恢复超过当前模型命令43/53ms可编辑窗口，不能直接部署。AirPods按用户要求排后续。见 [结果与限制](../../build/review/envelope-factors-v1/RESULTS.md)。

完整区间的诊断页为 `http://127.0.0.1:57134/interval.html`（服务参数 `--port 57134`）。同一段原声中，A 复用上一轮连续包络，B 使用既有主审完整区间，强度和淡变相同；B 是事后标签对照，不是实时模型成绩。页面问 B 是否仍明显突兀、是否影响正常词，使用独立 schema、草稿与 `interval-*.json`，不沿用旧“差不多”的答案。九项 HTTP 测试及 CtrlX 音频解码、草稿恢复、直接保存实测通过；测试反馈隔离，真实听感待反馈。详见 [材料和核验](../../build/review/interval-fade-v1/RESULTS.md)。

连续包络修复的独立对照页为 `http://127.0.0.1:57132/continuous.html`，运行同一服务时使用 `--port 57132`。它使用新的材料摘要、独立草稿和 `continuous-*.json` 反馈，不沿用旧听感答案。测试使用独立服务及 `build/review/continuous-fade-ab-v1/test-only-feedback/`；真实反馈仍写入 `build/review/portable-feedback/`。本次主审结论是两版差不多，进一步确认 B 仍有明显突兀或断续，不能记为听感通过。

两份当前小包（6条正常语音、Build7过渡听感）改用 `python3 Tools/DetectorReplay/portable_review_server.py`，地址分别为 `http://127.0.0.1:57130/normal.html` 和 `/smooth.html`。点击“保存反馈到本机”直接写入 `build/review/portable-feedback/`，显示成功才算交回，不依赖浏览器下载。原始离线HTML和音频保持不变；草稿按材料摘要保存在浏览器，未提交草稿不作为反馈。HTTP与浏览器测试使用独立目录，测试答案不得导入训练。运行相关测试：`python3 -m unittest discover -s Tools/DetectorReplay -p test_portable_review_server.py -v`。

2026-10-23新增[16号单条结论更正页](../../build/review/chinese-boundary-resolution-v3/README.md)：原边界保持不变时，允许复核者明确更正旧判断并说明原因；不自动改判旧导出。schema 3使用`import_boundary_resolution.py`，旧schema 1/2入口和证据保持不变。29项相关测试与4项浏览器交互通过，目前仍等待真实确认，不新增训练标签。

中文听审当前使用[可调整的9条收尾页](../../build/review/chinese-boundary-review-v2/README.md)。schema 2导出用`import_adjusted_boundary_feedback.py`校验，schema 1继续用`import_boundary_feedback.py`；两者都只写新的来源记录，不改历史CSV、自动接受疑难边界或生成训练标签。v2区分正常词整词保护和原单字目标，原16/15疑点持续保留交叉确认要求。

这是离线研究工具，只读取明确下载的公开数据，不读取系统音频或用户会议。依赖、模型、音频和标签摘要均记录到 JSON 报告。正式产品不依赖 Python，也不保存会议音频。

## 复现

在仓库根目录运行。要求 Python 3.12；依赖安装到项目自己的 `.venv`。

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r Tools/DetectorReplay/requirements.txt
.venv/bin/python Tools/DetectorReplay/prepare.py
.venv/bin/python Tools/DetectorReplay/prepare-zh.py
.venv/bin/python -m unittest discover -s Tools/DetectorReplay -p 'test_*.py'

# 真实节奏：每 20ms 才提交一个音频块，记录实际决策到达时间。
.venv/bin/python Tools/DetectorReplay/replay.py --pace realtime --seconds 180 \
  --report build/reports/kws-ami-es2002a-realtime-180s.json

# 整场快速诊断：仍逐块提交，无未来上下文，但使用模拟采集时钟加实际计算耗时。
.venv/bin/python Tools/DetectorReplay/replay.py --pace simulated \
  --report build/reports/kws-ami-es2002a-simulated.json
.venv/bin/python Tools/DetectorReplay/replay.py --suite custom-en --pace simulated \
  --report build/reports/kws-custom-ami-es2002a-simulated.json
```

英文基线首次下载约 96MB；中文准备工具从官方压缩包前部提取一条约 65MB 的近场录音，请求范围上限 128MiB，不下载整个训练集。数据写入忽略版本管理的 `.cache/baseline/`。校验失败时直接终止，不悄悄替换模型或数据。模拟节奏只用于快速诊断，不能替代真实节奏、音频设备或产品验收。

## 资源与署名

| 资源 | 来源与许可 | 本次用途 |
|---|---|---|
| 双语 3M KWS 模型，2025-12-20 | [作者模型页](https://modelscope.cn/models/pkufool/icefall-kws-zipformer-zh-en-3M-2025-12-20)，Apache 2.0；[官方运行说明](https://k2-fsa.github.io/sherpa/onnx/kws/pretrained_models/index.html) | chunk-8、encoder/joiner int8、单 CPU 线程 |
| AMI Meeting Corpus，AMI Consortium | [官方语料页](https://groups.inf.ed.ac.uk/ami/corpus/)，音频与转录 CC BY 4.0；下载包包含 `LICENCE.txt` | 英文 ES2002a 混合头戴麦克风音频与 A–D 四路词标签 |
| AliMeeting，Alibaba Group | [官方分发页](https://www.openslr.org/119/)，CC BY-SA 4.0 | 3 条中文近场录音，共 96.92 分钟；24 份句级转录，尚无已复核填充音标签 |
| sherpa-onnx / sherpa-onnx-core 1.13.8 | [官方仓库](https://github.com/k2-fsa/sherpa-onnx)，Apache 2.0 | 实验推理运行时 |
| NumPy 2.2.6 | [官方许可](https://github.com/numpy/numpy/blob/v2.2.6/LICENSE.txt)，BSD 3-Clause，二进制包另含第三方许可 | PCM 转换与统计，仅研究环境使用 |

具体下载地址、SHA-256、摘要来源和使用范围见 `resources.json`。模型作者的许可元数据查询入口为 `https://modelscope.cn/api/v1/models/pkufool/icefall-kws-zipformer-zh-en-3M-2025-12-20`，2026-10-15 返回 `Apache License 2.0`。模型归档内示例录音未用于效果评估。派生 AMI 标签保留原始词 ID、署名和许可；仅转换格式，不宣称完成边界复核。

## 评估边界

- ES2002a 是开发试验集；不能再用它的会话、同系列 ES2002 会话或相同说话人作为最终盲测数据。
- AMI 词时间戳不是已经复核的声学边界。全部 `boundary_reviewed` / `usage_reviewed` 仍为 `false`。目前没有人工盲听结果。
- KWS 检测事件不等于可安全衰减区间；token 时间戳只作诊断，不直接发送给播放核心。
- `available_at` 是结果实际可用时间。固定缓冲为 100ms，播放游标为 `available_at - 0.1`。已越过游标的音频不能再修改。
- `optimistic_remaining_fraction` 假定已知完美目标边界、忽略攻击/释放损失，计算理论最多还可处理多少目标音频。它不是实际覆盖率，也没有实际衰减输出。
- 匹配按词标签与到达窗口做初筛，窗口放宽到目标结束后 750ms。未匹配检测只是待复核项，不能直接称为语义误伤率；超晚的真命中也可能在其中。
- 自定义词语报告 20 条预先列定英文规则。出现次数为 0 的规则不算成功；仍缺中文代表规则、相似负例和主观效果验证。
- KWS 回放在输入末尾不补未来静音，不调用整段识别或结束刷新。所有标签均留在分母，不能按模型置信度筛选。下述原生 ASR 对照另行记录 EOF 刷新，但同样排除其结果。

已导入 AliMeeting 的 3 条中文试验音频并校验摘要，尚未完成填充音边界标注，因此不产生中文覆盖率报告。[AISHELL-4 分发页](https://openslr.org/111/)与[供应方官网](https://www.aishelltech.com/aishell_4)的许可描述不同，暂不纳入；[MagicData-RAMC 公开分发](https://www.openslr.org/123/)标注非商业许可，暂不作为本项目的商业模型训练来源。

后续需要专用因果声学检测实验、按说话人隔离的训练/验证集以及人工复核。目前基线不满足 S1 放行条件。

## 末尾 blank 等待对照

`replay.py --trailing-blanks` 暴露研究用的结果确认参数，默认仍为 `1`，负值直接拒绝。核对 [sherpa-onnx 1.13.8 解码器](https://github.com/k2-fsa/sherpa-onnx/blob/v1.13.8/sherpa-onnx/csrc/transducer-keyword-decoder.cc#L146)发现，它使用严格大于比较：配置 `1` 要求至少两个 blank 帧，配置 `0` 仍要求至少一个。这个参数不改变编码器分块，也不保证关键词边界安全。

保持模型、关键词表、音频、标签、阈值、20ms 输入块和 100ms 播放预算相同，串行运行四组模拟节奏对照：

```sh
for kws_suite in fillers-en custom-en; do
  for kws_blanks in 1 0; do
    .venv/bin/python Tools/DetectorReplay/replay.py --suite "$kws_suite" \
      --pace simulated --trailing-blanks "$kws_blanks" \
      --report "build/reports/kws-trailing-${kws_suite}-b${kws_blanks}-simulated.json"
  done
done
```

| 词表 / 配置 | 检测次数 | 匹配标签数 | 未匹配检测 | 乐观时效通过数 |
|---|---:|---:|---:|---:|
| 填充音 / 1 | 14 | 6 | 8 | 0/98 个长事件 |
| 填充音 / 0 | 17 | 6 | 11 | 0/98 个长事件 |
| 自定义词语 / 1 | 48 | 35 | 13 | 0/20 条规则 |
| 自定义词语 / 0 | 49 | 34 | 15 | 0/20 条规则 |

长事件要求至少一半时长尚可处理；规则要求过半出现至少剩余 60ms。两者均假设已知完美边界，未渲染增益，也未证明听感或语义安全。减少等待后，共同匹配的 6 个填充音中 3 个、31 个自定义事件中 7 个提前一个 160ms 分块到达，但通过数没有增加；未匹配检测也不能直接当作误伤。

配置 `1` 重现了原报告的关键词、采集到达点、token 时间戳和解码步序列。另用内存中的一秒零信号检查就绪节奏，两种配置都在输入到达 320/480/640/800/960ms 时可解码；20ms 投喂不代表每 20ms 产生一次模型结果。当前模型元数据为 `T=29`、`decode_chunk_len=16`，见 [就绪检查实现](https://github.com/k2-fsa/sherpa-onnx/blob/v1.13.8/sherpa-onnx/csrc/keyword-spotter-transducer-impl.h#L174)。这不是实际语音识别延迟的完整分解。

汇总及输入摘要位于 `build/reports/kws-trailing-comparison.json`，四份回放报告保留完整事件。12 项现有测试及非法参数检查通过；原报告和人工复核 CSV 未修改。本轮没有做真实节奏、设备或听感验收，也未启用新配置。仅减少末尾等待不足以使当前模型通过 S1，仍需真正更低延迟的检测方案。

## 原双语 KWS 缩短分块预检

2026-10-19 使用作者 checkpoint 和固定 Icefall 源码验证：降采样因子为 1/2/4/8/4/2，原路径最低对齐分块为 8（160ms）。16/8 正对照通过；4/2（80/40ms）被官方 mask 检查拒绝，流式 trace 在不整除的降采样层 reshape 失败。eager 重复末帧后能执行，不等于支持原模型流式导出。五层实际权重与两份官方 FP32 ONNX 的折叠权重匹配，现有模型也拒绝缩短后的输入形状，见[完整预检](../../build/research/kws-short-chunk-v1/RESULTS.md)。

没有完成短分块整模型导出、语音回放或物理测量，不产生新的质量分数；此前 0/20 自定义规则时效结论保持。不能只改元数据或去掉断言后将其集成，架构/缓存时序变化需要作为新的适配候选验证。产品未改，工程联调继续独立推进。

## Nemotron 原生流式对照

固定 [NVIDIA Nemotron 3.5 ASR Streaming 0.6B](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b/tree/ea30d66debe3740a08b573244286791d423d6b3e) 作者 Q8_0 GGUF，742,090,464 字节，SHA-256 `3fc991d3badad7277c11030a7519832cddaf2057aafed6d4b25147e953a070b1`。作者模型卡明确列出 OpenMDW-1.1，原模型卡、许可页面与摘要保存在 `.cache/pretrained/nemotron-3.5-asr/`。本实验只验证英文；模型支持普通话不等于本项目已验证中文效果。

使用 [NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp/tree/083861c241061562b8ec29eb06d7f6cdc3af8775) 原生 C ABI 与 Metal 后端，固定运行时、llama.cpp 和 SentencePiece 源码版本。运行时与 SentencePiece 为 Apache 2.0，llama.cpp 为 MIT；保留第三方许可。源码归档 URL、摘要及编译产物收据在 `build/research/nemotron-native-v1/source-resources.json`、`build-receipt-v2.json`。构建关闭麦克风、服务端、TTS、翻译和说话人分离，不改变系统音频设备。

`experiment-plan-v2.json` 固定 RNNT 右上下文 0、80ms 分块、20ms 投喂、100ms 播放缓冲、`en-US`、贪心解码、无关键词加权、无端点切分。先回放 180 秒，再以相同设置回放完整 1,272.64 秒。`probe.cpp` 只逐块提交公开 AMI 音频；模拟采集时钟累加实测 push/next 工作与积压，结果到达计时不含后续文本匹配、IPC 或设备输出。EOF 刷新单独记录并排除评分。

第一轮 `smoke-180/` 在推理前因通用 CTC 配置为零被运行时拒绝。探针随后补齐官方示例的 CTC 默认值；这些字段不参与 RNNT 分块，右上下文保持 0。旧源码、二进制、计划和失败日志保存在该目录，修正后的结果为 `smoke-180-v2/` 与 `full-session/`。运行时日志确认 `backend=MTL0`、`head=rnnt`、`step=80ms`。

在已准备好的本地研究环境复现；输出目录必须不存在：

```sh
.venv/bin/python build/research/nemotron-native-v1/run.py \
  --seconds 180 --right-context 0 --gpu 0 \
  --output build/research/nemotron-native-v1/repeat-180
.venv/bin/python build/research/nemotron-native-v1/run.py \
  --seconds 1272.64 --right-context 0 --gpu 0 \
  --output build/research/nemotron-native-v1/repeat-full
.venv/bin/python build/research/nemotron-native-v1/analyze.py \
  build/research/nemotron-native-v1/repeat-full \
  --output build/research/nemotron-native-v1/repeat-full/verification.json
```

| 完整英文试验录音，原标签与时效口径 | 填充音检测 / 匹配 | 长填充音半时长仍可处理 | 自定义检测 / 匹配 | 自定义规则时效通过 |
|---|---:|---:|---:|---:|
| 原 KWS，末尾 blank=1 | 14 / 6 | 0/98 | 48 / 35 | 0/20 |
| Nemotron，首次文本命中，允许未完成末词 | 64 / 59 | 19/98 | 119 / 101 | 2/20 |
| Nemotron，文本词边界确认 | 64 / 48 | 0/98 | 113 / 78 | 0/20 |

首次文本命中只作乐观诊断：例如模型后来将 `design` 扩展为其他完整词，本轮有六个自定义命中未保留为完整词匹配。因此不能按该策略提前弱化声音。文本词边界策略要求后续词或分隔符已出现，仍不代表声学边界或语义安全。全部 20 条规则保留在分母，其中 16 条出现、共 128 个标签；弱标签尚未人工复核。未匹配检测也不能直接视为误伤。

把相同文本序列的计算等待设为零，首次文本命中的长填充音通过数仅从 19/98 变为 21/98，自定义仍为 2/20；文本词边界确认策略仍为 0/98、0/20。在既定匹配窗口内，词边界确认后匹配的填充音/自定义事件，结果相对标签结束的到达滞后中位数约 490/476ms；此统计不包含漏检和超出结束后 750ms 窗口的结果。该配置的主要时效障碍来自识别确认等待，不能仅靠加快计算补齐。

完整回放共提交 20,362,240 个样本、63,632 个输入块，尾部未丢样。每次 20ms 投喂的工作耗时 P50/P95/P99 为 0.387/21.066/24.666ms，最大 225.884ms，计算实时因子约 0.264。最大耗时出现在采集 180ms 时的启动计算；未用平均速度掩盖启动积压。识别器创建耗时另计约 62.96ms，不等同于全部首次推理成本。权重文件为 742MB，研究进程峰值 RSS 约 1.208GB，高于初始 250MB 资源目标；RSS 包含文件读取和研究状态，不能当作优化后产品总内存的测量。

当前 C ABI 设置 `enable_word_time_offsets=true` 后，中间结果依然没有词时间戳。上游 `RecognitionStream` 默认关闭 `interim_words_`，C ABI 没有打开它；两次回放均证实中间词记录为零。整场 EOF 才返回 2,281 条词记录，已排除评分。故本轮只能按标签边界做乐观时效估算，没有可直接用于实际增益的在线声学区间。

两份 `verification.json` 核对完整输入步序、模拟积压递推、来源摘要、文本仅追加及全部保存评分；`prefix-verification.json` 核对 16 项编译收据来源，短回放和整场前 180 秒的 391 次非 EOF 文本更新及采集位置完全相同。3 项文本边界测试和 12 项既有 DetectorReplay 测试通过，中文人工复核表未变。以上是已保存回放的核验，未重复运行新一轮模型性能测量。

本配置未通过时效必要条件，没有进入增益或实机产品链路。它不否定其他训练/解码路线，但不足以替换现有 KWS；继续研究时应先证明候选能在预算内产生可用事件。中文、正常语音保护、真实设备延迟和听感仍未验收。

## 中文候选与人工复核

```sh
# 独立入口：导入固定的 24 份 TextGrid 和 3 条音频，已有文件只校验，不重复下载。
.venv/bin/python Tools/DetectorReplay/prepare-zh-labels.py
# 只向新目录导出；默认目录已存在时拒绝覆盖，可用 --output 指定另一目录。
.venv/bin/python Tools/DetectorReplay/export-zh-review.py
# 复核完成后导入；也可导入部分完成的表，完全空白的行保留为待定。
.venv/bin/python Tools/DetectorReplay/import-zh-review.py
```

固定资源与 SHA-256 见 `alimeeting-resources.json`。下载使用官方 ModelScope ZIP 的 HTTP Range，只提取选定成员；仅下载转录时上限 8MiB，涉及音频时上限 192MiB，服务端不支持精确范围或摘要不符即终止。ModelScope 目录另列 Apache 2.0，本研究子集保留原始 OpenSLR 的 CC BY-SA 4.0 署名与许可。缓存与裁剪片段均不进入产品包。

24 份句级转录包含 6,773 条语句，索引出 267 个呃/额字符，其中 255 个填充用法候选、12 个词义候选；这些都需要听原声确认。7 个独立目标字也没有经复核的声学边界。转录未出现目标字不证明音频中没有填充音。采样按房间、文件名和候选类型选择，不具代表性；已用于研究的会话、说话人不得进入最终盲测集。

`build/review/mandarin-pilot/` 包含 23 段带上下文的原声片段，合计 165.21 秒、32 条复核记录。目录内 `README.md` 解释字段与原始录音坐标。导入器核验片段、原声和不可编辑来源字段，检查填写完整性、有限时间及片段范围；结果写入 `build/reports/mandarin-reviewed.json`，不修改 `review.csv`。不确定或重叠记录不会成为无重叠填充音训练候选，导入本身也不代表盲听或验收完成。

2026-10-15：用户暂不方便人工复核，保留材料待办。中文初筛时的 96.92 分钟，加上首轮英文 79.10 分钟，共 176.02 分钟原始音频；后续[声学对照实验](../AcousticBaseline/README.md)扩充英文后，中英文共 314.46 分钟。这些时长不能算作已复核的训练或验收数据。

2026-10-19：用户确认一人主审、疑难项交叉确认，[中英20条小包](../../build/review/model-quality-pilot-v1/README.md)已准备。使用 `python3 Tools/DetectorReplay/quality_review.py` 只读校验，输出 `build/reports/model-quality-pilot-reviewed.json`。该表采用**片段内秒数**，与旧中文表的原录音坐标不同；工具根据源采样位置换算，核验冻结来源列、完整原声摘要与裁片PCM。空白/未完整/待交叉/不确定分别记录，只有完整主审、默认目标、无重叠且不待交叉的填充记录列为正例候选；不修改标签、不直接生成训练掩码、不计算双人一致率。部分填写允许保留，非法值或来源变化明确报错。单元检查：`python3 -m unittest discover -s Tools/DetectorReplay -p 'test_*review*.py' -v`。


## 中文听审页反馈导入

2026-10-21新增`import_boundary_feedback.py`，校验听审页导出JSON对应的原表、清单、候选和四份音频，逐样本检查目标及前后切片；根据三个答案重算确认状态，拒绝过期版本、重复编号、被改坐标或伪造的确认状态。用法复核者与边界复核者分别记录，源录音坐标按精确采样起点换算。未答、疑难或原判断冲突保持未确认，原CSV及音频不变，只写新的校验报告；不据此声称40ms精度、交叉复核或训练/最终验收通过。

```sh
.venv/bin/python Tools/DetectorReplay/import_boundary_feedback.py \
  --feedback /path/to/hearlo-boundary-feedback.json \
  --output build/reports/chinese-boundary-feedback-validated.json
.venv/bin/python -m unittest discover -s Tools/DetectorReplay -p 'test_boundary_feedback.py' -v
```

11项新增导入测试、18项既有复核测试及7项页面导出检查通过；真实材料配合明确标记的合成答案完成整链路核验，129份原材料在核验时保持不变，合成反馈/输出在临时目录中清理。见[核验记录](../../build/research/boundary-feedback-import-v1/verification.json)。这些是工具验证，不是新增人工标签。
