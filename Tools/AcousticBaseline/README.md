# 因果声学检测实验

2026-10-30新增[统一主审连接与源监督版本](../../build/research/chinese-reviewed-evidence-v1/RESULTS.md)：primary_evidence.merge_primary_evidence只接收已由原包／人答／源摘要核准的旧确认，拒绝覆盖相反的已接受范围，不从转录或词名生成音类。3个早期填充音和余额整词的证据入口已接回，5条旧缺证据项仍未知；4项连接测试及325条源记录核验通过。当前没有新增合格检测器。定向检查：`.venv/bin/python -m unittest discover -s Tools/AcousticBaseline -p test_primary_evidence.py -v`。

2026-10-26后续已完成[G0来源分组、M0机制及G1真实受限适配](../../build/research/distilhubert-group-adaptation-v1/RESULTS.md)：当前开发未参与，4组留出复现保护失败；最后编码块适配对相同均衡采样控制只将高置信目标误判格108降至97、目标格命中79.86%降至77.92%，未达至少减半门槛，当前配置停止。17项新测试和独立来源／梯度／前缀／概率核验通过。优先核跨人正负数据覆盖，既有反馈继续复用，不再扩大模型或扫参；没有合格产品候选或新的质量／延迟资格。下方“下一项G0／时序头／待E0”为历史安排。

2026-10-26已完成[首轮中文动作头](../../build/research/distilhubert-action-head-v1/RESULTS.md)：可靠主审与来源角色检查满足E0后，冻结独立DistilHuBERT，仅训练1538参数二分类头2000步。隔离开发36完整片段／222.79秒、最高预定阈值长目标3/4有效，但18个应保留区间有3个被衰减，当前配置停止，不再扫描阈值或运行第二种子。原增益、100ms／150ms预算及产品未启用状态不变。下方旧英文工具与此前E0等待描述为历史状态。

本工具训练英文 `um/uh` 声学原型，按音频时间逐帧运行 ONNX，再用 Hearlo 的 C++ `DelayLine` 渲染实际增益。它是 S1 研究基线，当前效果不满足发布要求，不能用于用户会议。

2026-10-25新增`joint_action_policy.ActionPolicy`供双格前缀和后续二分类动作头共用：输入真实16kHz源采样区间、每格类别概率与单调可用时间，输出原`render_gain`可接收的命令。默认弱化类为1；旧五类头显式传入`(2,3,4)`。连续确认按480源采样累计，缺口中断，重复格不累计／回改，最多回溯1,600采样；原10ms输入与三帧规则一致，20ms输入通常40ms确认。未知区间不由该策略生成监督标签。

8项策略测试及3项原生正例／过期／缺口测试通过。[旧英文头双格匹配诊断](../../build/research/distilhubert-paired-head-baseline-v1/RESULTS.md)在固定epoch12／0.995下全程无动作，不能直接用于中文，也不触发阈值扫描。新中文动作头仍待E0，不因时效预检通过而启动训练或放行产品。

```sh
.venv/bin/python -m unittest discover -s Tools/AcousticBaseline -p 'test_joint_action_policy.py' -v
```

## 复现

先完成 [公开资源准备](../DetectorReplay/README.md)，然后在仓库根目录运行：

```sh
uv pip install --python .venv/bin/python -r Tools/AcousticBaseline/requirements.txt
cmake -S . -B build/debug -DCMAKE_BUILD_TYPE=Debug
cmake --build build/debug --parallel 4
ctest --test-dir build/debug --output-on-failure

.venv/bin/python Tools/AcousticBaseline/prepare.py
.venv/bin/python -m unittest discover -s Tools/AcousticBaseline -p 'test_*.py'
.venv/bin/python Tools/AcousticBaseline/train.py
.venv/bin/python Tools/AcousticBaseline/replay.py --split development \
  --report build/reports/acoustic-development.json
.venv/bin/python Tools/AcousticBaseline/replay.py --split pilot \
  --report build/reports/acoustic-pilot.json
.venv/bin/python Tools/AcousticBaseline/replay.py --split pilot --pace realtime \
  --seconds 180 --thresholds 0.5 0.9 0.995 \
  --report build/reports/acoustic-pilot-realtime-180s.json

# 生成公开语料的原声/处理声片段和人工复核表。
.venv/bin/python Tools/AcousticBaseline/export-review.py
```

模型保存在 `build/models/acoustic-en-pilot/`；特征和临时标签在 `.cache/acoustic/`；报告与概率序列在 `build/reports/`。这些都是授权公开语料的实验产物，不包含用户会议。训练不下载预训练权重、不调用远程推理。下载依赖和公开资源后，可离线训练及回放。

准备工具拒绝覆盖已有完整数据集，训练工具拒绝覆盖已有模型目录；再次实验请使用新的 `--output`，保留已有模型对应的数据摘要。

## 数据边界

| 划分 | 会话 | 时长 | 用途 |
|---|---|---:|---|
| 训练 | ES2003a、ES2004a | 36.49 分钟 | 特征均值/方差、类别权重和模型训练 |
| 开发验证 | ES2006a | 21.41 分钟 | 选择训练轮次、观察阈值取舍 |
| 试验 | ES2002a | 21.21 分钟 | 与已有 KWS 基线比较，不是最终盲测集 |

数据来自 [AMI Consortium 的官方语料](https://groups.inf.ed.ac.uk/ami/corpus/)，音频与转录采用 CC BY 4.0。下载地址和 SHA-256 固定在 `sessions.json`。准备工具读取 AMI `global_name` 说话人标识，检测跨划分交叉时直接失败，而不是仅按文件名判断隔离。

AMI文字来自发布者人工转录，词级时间由强制对齐产生；由这些层转换出的Hearlo动作标签尚未完成项目级用法、声学边界和可听重叠抽检。这不表示原数据没有人工标签，也不要求用户逐条重做发布者的标注。正常语音负例按非填充词区间构建；填充音与其他说话人重叠时，训练标签改为不确定，评估仍统计重叠的正常词被衰减的情况。转录前后的未标注区间不作为已确认静音参与训练。原始标注中的长填充音保留在评估分母。

目前训练数据没有独立可靠的 `er/erm` 类标签，也没有中文样本；模型卡记录该类训练帧为 0。[AMI 转录规范](https://groups.inf.ed.ac.uk/ami/corpus/regularised_spellings.shtml)将纯元音犹豫音统一写为 `uh`，元音加鼻音统一写为 `um`，因此不能仅凭缺少 `er/erm` 拼写推断声学变体完全不存在，也不能据此宣称这些变体已验证。已准备的 AliMeeting 中文音频尚待标注，未混入本次训练。最终训练/评估仍需扩充语言、说话人、设备与编解码场景，以及正常同音词和多人重叠负例。

AMI 的词级时间由[强制对齐](https://groups.inf.ed.ac.uk/ami/corpus/transcription.shtml)得到，不是已逐个复核的填充音声学边界。准备工具会记录缺少时间戳的末尾词，并排除无法定位的尾段；句中或开头缺少时间戳时直接停止。标为 `trunc=true` 的目标词保留候选记录，但对应帧不参与训练损失，避免把未知词片段自动当作填充音正例。

当前准备工具同时读取有时间区间的 `vocalsound`（笑声、咳嗽等）与 `gap`（听不清内容）：与其重叠的填充音正例帧改为不确定，正常词掩码及原始候选事件保留。`disfmarker` 是语流中断标记，不是填充音或独立声音区间；零时长声音标记也不扩展出猜测区间。缺失或非有限时间直接报错。发现有限但倒置的起止时间时，保留原始值与警告，将两端之间的帧排除出训练，并纳入不确定声音掩码；这只是隔离可疑范围，不能视为修正了声学边界。

2026-10-15 另核查了公开候选资源，未导入新语料。[PodcastFillers 的发布条款](https://zenodo.org/records/6609215)明确排除商业产品开发及使用其元数据所开发技术的商业部署，因此没有用于本项目训练。[DisfluencySpeech 作者数据卡](https://huggingface.co/datasets/amaai-lab/DisfluencySpeech/blob/main/README.md)声明 Apache 2.0，提供单说话人录音及不同版本的转录，但所列字段没有填充音声学起止时间；据此不能把它当作已解决边界复核缺口的数据源。这不是穷尽所有公开资源的结论。

2026-10-16 继续核查中文监督资源，未导入新音频或标签：[RealTalk-CN](https://huggingface.co/datasets/BAAI/RealTalk-CN) 与 [StammerTalk](https://huggingface.co/datasets/AImpower/MandarinStutteredSpeech) 的公开说明为 CC BY-NC-SA 4.0；后者的 `/i` 标签还明确排除不打断语流的自然插入音，不能直接视为 Hearlo 填充音标签。[DUEL 论文](https://aclanthology.org/L16-1281/)第 8 节将 PDDL 许可限定于转录和标注，音频需要单独协议；[粤语语料作者说明](https://github.com/saniama96/cantonese-disfluency-dataset)为 CC BY-NC 4.0，语言也不是普通话。上述来源未补齐当前中文声学监督缺口，没有提交访问申请或联系作者。公开元数据、页面和论文快照、固定 revision 与摘要见 `build/research/mandarin-supervision-audit-20261016/`；API 未提供的许可字段没有推断填入，HF 受限的 raw 文件访问也没有被当作成功下载。这是四项候选的有界核查，不表示不存在其他可用语料。

## 扩充训练对照

`sessions-expanded.json` 固定新增 6 场官方 AMI 录音及摘要，覆盖 Edinburgh、Idiap、TNO 的更多说话人。训练集由 36.49 分钟/8 人扩至 174.92 分钟/32 人；开发集 ES2006a 和试验集 ES2002a 的音频、特征、标签与事件保持不变，三组说话人不交叉。英文原始音频合计 217.54 分钟；连同中文材料共 314.46 分钟，均不等于完成了人工复核。

以下 `v2` 是保留的历史实验；其标签还没有读取非词语声音。当前导入规则还包含后续的占位符隔离与正常词交界保护，见下文 `v4`/`v5` 数据修正；不能用当前源码重建并声称得到旧版本数据。

`v2` 数据排除了 ES2008a 的两个无时间戳末尾词所在尾段，以及 TS3004b 中唯一标为截断词的 `er` 区间。模型仍有 64,709 参数，采用相同初始化种子与 12×100 次更新预算；均值、方差和类别权重由新训练集重新计算。原模型与数据保留，早期 `acoustic-en-expanded` 模型未采用。

本轮仍未通过信号代理门槛：阈值 0.5 时，开发集有效覆盖 4/85、正常词衰减区间约 171.27 次/小时；试验集为 4/98、约 482.71 次/小时。阈值 0.9 时两组上述风险代理值均为 0，有效覆盖也为 0。比较报告为 `build/reports/acoustic-expanded-v2-comparison.json`；它不是盲听误伤率，也不证明增加训练数据或该模型结构在其他训练预算下均无效。未启用任何新阈值或模型。

## 非词语声音与异常时间戳对照

```sh
.venv/bin/python Tools/AcousticBaseline/prepare.py \
  --manifest Tools/AcousticBaseline/sessions-expanded.json --output .cache/acoustic-expanded-v3
.venv/bin/python Tools/AcousticBaseline/train.py --data .cache/acoustic-expanded-v3 \
  --output build/models/acoustic-en-expanded-v3 --epochs 12 --steps 100 --width 64 --seed 24
.venv/bin/python Tools/AcousticBaseline/replay.py --data .cache/acoustic-expanded-v3 \
  --model build/models/acoustic-en-expanded-v3 --split development --pace simulated \
  --core build/local/libHearloReplayCore.dylib --report build/reports/acoustic-expanded-v3-development.json
.venv/bin/python Tools/AcousticBaseline/replay.py --data .cache/acoustic-expanded-v3 \
  --model build/models/acoustic-en-expanded-v3 --split pilot --pace simulated \
  --core build/local/libHearloReplayCore.dylib --report build/reports/acoustic-expanded-v3-pilot.json
```

已有上述输出时，应另选路径，保留本次记录。`v3` 与 `v2` 的音频、特征、正常词掩码、候选事件及说话人划分逐项相等。训练/开发/试验集中分别有 1,313/212/124 个 10ms 填充音正例帧改为不确定。IS1001a 的咳嗽、TS3004b 的听不清内容、ES2002a 的笑声各有一条时间倒置记录；隔离其两端之间的区间，分别在训练/开发/试验集中新增 338/0/232 个忽略帧。原有尾段和截断词忽略区间保留。精确审计见 `build/reports/acoustic-expanded-v3-data-audit.json`。

固定同一模型结构、种子 24、12×100 次更新和依赖版本，重新计算训练归一化统计与类别权重。开发损失最低的第 12 轮导出 ONNX，数值一致性最大绝对误差 1.19e-7。旧模型概率与到达时间序列保留，用新标签及同一原生核心重算，以区分评分口径变化和模型变化；这没有改写旧模型的数据摘要绑定。

| 同一 `v3` 评分口径 | `v2` 模型有效长事件 | `v3` 模型有效长事件 | `v2` 正常词衰减区间/小时 | `v3` 正常词衰减区间/小时 |
|---|---:|---:|---:|---:|
| 开发集，阈值 0.5 | 4/85 | 6/85 | 171.27 | 199.35 |
| 试验集，阈值 0.5 | 4/98 | 4/98 | 483.77 | 643.89 |
| 开发集，阈值 0.9 | 0/85 | 0/85 | 0 | 0 |
| 试验集，阈值 0.9 | 0/98 | 0/98 | 0 | 0 |

旧模型按旧标签重算的 16 组指标及每个事件结果与历史报告完全一致。表中试验集旧模型的风险频率略有变化，是因为 `v3` 隔离了倒置标注区间，缩短了两模型共用的评估分母。阈值 0.5 下，开发/试验集不确定声音被衰减时长，旧模型为 0.146/0.041 秒，新模型为 0.227/0.079 秒；它们不是新增人工误伤结论。

两模型各 16 个阈值/数据集组合均未同时通过覆盖和正常词衰减代理门槛。标签处理更完整，但本次固定预算训练没有解决检测效果，也未启用新模型。16 项 Python 测试通过；数据审计、两场整段模拟回放及旧模型重评分完成，未做本轮实时/实机听感测试。中文复核表与原始英文模型/数据摘要保持不变。

报告为 `build/reports/acoustic-expanded-v3-{development,pilot,comparison}.json`；重评分脚本为 `build/reports/acoustic-expanded-v3-compare.py`，报告包含源文件、模型、数据与概率摘要。准备、训练和回放日志使用同名前缀。人工复核继续暂缓，S1 未通过。

## 模型规模对照

技术方案建议约 1–3M 参数的实验模型，初版 64,709 参数仅用于跑通链路。容量对照将通道宽度由 64 增至 256，得到 996,101 参数，约为原来的 15.39 倍。两者使用完全相同的 `v3` 数据、特征、63 帧历史窗口、随机种子 24、12×100 次更新和训练配置；更大模型消耗更多计算，不能称为相同计算预算。

```sh
.venv/bin/python Tools/AcousticBaseline/train.py --data .cache/acoustic-expanded-v3 \
  --output build/models/acoustic-en-expanded-v3-w256 --epochs 12 --steps 100 --width 256 --seed 24
.venv/bin/python Tools/AcousticBaseline/replay.py --data .cache/acoustic-expanded-v3 \
  --model build/models/acoustic-en-expanded-v3-w256 --split development --pace simulated \
  --core build/local/libHearloReplayCore.dylib --report build/reports/acoustic-expanded-v3-w256-development.json
.venv/bin/python Tools/AcousticBaseline/replay.py --data .cache/acoustic-expanded-v3 \
  --model build/models/acoustic-en-expanded-v3-w256 --split pilot --pace simulated \
  --core build/local/libHearloReplayCore.dylib --report build/reports/acoustic-expanded-v3-w256-pilot.json
```

实验参数在训练前记录于 `build/reports/acoustic-width-comparison-plan.json`。模型仍按开发集加权交叉熵最低轮次选择；不以试验集结果改选模型。阈值维持 0.5/0.7/0.8/0.9/0.95/0.98/0.99/0.995，不自动调整或启用。

另核查当前标签下的乐观可处理上限：开发集 85 个长事件中有 75 个、试验集 98 个中有 86 个，其至少一半区间不与正常词或不确定声音掩码重叠；加入训练忽略区间保护后计数不变。报告为 `build/reports/acoustic-v3-mask-ceiling.json`。该计算没有考虑推理、边界误差或增益淡入淡出，只是必要条件的乐观上界，不能作为已达到的覆盖率。它说明当前低覆盖不能仅由保护掩码解释。

训练完成 12 轮，共约 403 秒；开发损失最低的第 7 轮被选中，加权交叉熵为 0.62719，小模型为 0.65697。ONNX 为 3,999,149 字节，20 组导出一致性最大绝对误差 2.98e-7。实际训练权重的未来扰动检查通过，63 帧 ONNX 窗口与较长 PyTorch 序列的同一时刻输出相符。两模型归一化均值/方差、类别权重、样本计数及数据摘要一致。

| 数据与阈值 | 64 宽度有效长事件 | 256 宽度有效长事件 | 64 宽度正常词衰减区间/小时 | 256 宽度正常词衰减区间/小时 |
|---|---:|---:|---:|---:|
| 开发集，0.5 | 6/85 | 6/85 | 199.35 | 199.35 |
| 试验集，0.5 | 4/98 | 0/98 | 643.89 | 78.36 |
| 开发集，0.9 | 0/85 | 0/85 | 0 | 22.46 |
| 试验集，0.9 | 0/98 | 0/98 | 0 | 0 |

开发集阈值 0.5 下，达到半时长衰减的事件从 10 个增至 18 个，但新模型其中 11 个涉及邻近正常词衰减、1 个涉及不确定声音，因此有效计数仍为 6。试验集所有扫描阈值的有效计数均为 0。较低开发损失没有转化为该试验会话的有效覆盖；这只是一个种子、固定更新预算和未经人工复核标签下的结果，不能据此断言更大模型或其他训练方法均无效。

两场模拟回放的每帧特征与推理耗时 P95 分别为 1.835/1.790ms，最大值为 31.992/5.849ms；没有额外右侧上下文，也没有增加 100ms 播放缓冲。这不是实时设备、XPC 或整机延迟证据。旧模型保存的概率和到达时间在当前原生核心下重算，16 组指标及全部事件结果与历史报告逐项一致。

报告为 `build/reports/acoustic-expanded-v3-w256-{development,pilot}.json` 和 `build/reports/acoustic-width-comparison.json`，后者包含逐帧诊断、有效事件增减、模型与来源摘要。对照脚本为 `build/reports/acoustic-width-compare.py`。没有阈值同时通过覆盖与正常词衰减代理门槛；未运行新模型的实时/实机听感验收，未启用新模型，人工复核继续暂缓。

## 训练音量增强对照

训练审计未发现额外的填充音过采样：会话均匀抽取后，目标帧约占 5.7%，按现有类别权重计算约占损失权重总量的 17.1%。不同训练会话的正常词区间 log-Mel 总能量中位数相差约 28dB。开发集均匀抽查 1,024 个窗口时，原百万参数模型在原声降低 6/12/18dB 后分别有 41/102/144 个分类发生改变。这是音量敏感性的证据，不能单独解释全部误检原因。

增加默认关闭的训练参数 `--max-attenuation-db`。本次每个训练片段从 `[0, 18]` dB 均匀抽取一个衰减量，完整历史和目标帧使用同一增益；特征变换为 `max(log_mel - db*ln(10)/10, log(1e-8))`。只做衰减使缓存特征的能量下限仍正确，测试已与直接衰减原 PCM 后提取特征比较。独立随机源不改变原采样序列；不在回放或产品输入上自动调整音量。

```sh
.venv/bin/python Tools/AcousticBaseline/train.py --data .cache/acoustic-expanded-v3 \
  --output build/models/acoustic-en-expanded-v3-w256-gain18 \
  --width 256 --epochs 12 --steps 100 --seed 24 --max-attenuation-db 18
.venv/bin/python Tools/AcousticBaseline/diagnose-levels.py \
  --models build/models/acoustic-en-expanded-v3-w256 build/models/acoustic-en-expanded-v3-w256-gain18 \
  --report build/reports/acoustic-gain-levels-new.json
```

已有模型目录或诊断报告时须另选输出路径。实验计划在训练前固定为 `build/reports/acoustic-gain-plan.json`，旧训练源码保存在 `acoustic-gain-source-before/`。19,200 个接受采样的位置摘要与旧采样器逐项生成的摘要一致；数据、归一化统计、类别权重、结构和更新步数不变。开发损失最低的第 12 轮导出，损失由原对照的 0.627 降为 0.594，ONNX 导出一致性最大绝对误差为 `1.79e-7`。

相同开发窗口下，增强模型降低 6/12/18dB 后的分类变化数为 16/31/57，少于原对照。但原音量下 54 个暂定目标帧的正确目标分类由 20 增至 29 时，753 个正常帧的目标误分类也由 9 增至 14；不能把稳定性提升等同于正常语音保护达标。完整诊断保存在 `build/reports/acoustic-gain-levels.json`，它不包含连续增益渲染或人工听感判断。

两场原音量完整回放均使用 100ms 缓冲、相同增益核心及预定的 8 个阈值。阈值 0.5 时，开发集有效长事件从 6/85 增至 10/85，试验集从 0/98 增至 10/98；对应正常词衰减区间由 199.35/78.36 次每小时增至 348.16/913.02。阈值 0.9 时为 1/85 和 0/98，风险代理仍为 33.69/6.81 次每小时；到 0.98 两组风险代理及有效覆盖均归零。没有扫描点同时达标，模型未启用。

特征加推理的模拟回放耗时 P95 为 1.850/1.839ms，最大为 13.305/26.173ms。针对计算延迟另作事后诊断：保留全部预测与确认规则，只把计算等待设为零；阈值 0.5 的有效覆盖、半时长覆盖、正常词衰减时长和区间数均完全不变。这说明在这两场录音和该设置下，仅加快计算不能补上效果差距；它不证明识别确认足够早，也不证明整机 P95 新增延迟 ≤150ms。

22 项 Python 测试、非法增强参数拒绝、真实训练权重因果性及有界 ONNX 窗口一致性通过；后者最大误差 `1.19e-7`。旧模型 16 组阈值的全部指标及事件记录在当前核心下精确复现。新模型源码快照位于模型目录的 `source/`，数据/模型/源码摘要与中文待审表均已核对。报告为 `acoustic-gain18-development.json`、`acoustic-gain18-pilot.json`、`acoustic-gain-comparison.json`、`acoustic-compute-delay.json`，均位于 `build/reports/`；相应审计脚本为该目录的 `acoustic-gain-compare.py` 和 `acoustic-compute-delay.py`。人工复核仍暂缓，S1 未通过，没有新实机或听感验收。

## 预训练表征离线对照

固定 [DistilHuBERT 作者权重](https://huggingface.co/ntu-spml/distilhubert/tree/fa87d96265d6b7af66e112faff6ff44df419cec9)（模型卡 Apache 2.0），只训练线性分类头。编码器为 23,491,968 参数，保持冻结；取最终层 768 维表征。权重、配置及模型卡摘要见 `distilhubert-resource.json`，训练前固定的实验规则见 `distilhubert-frozen-plan.json`。AMI 数据沿用上述 v3 会话/说话人划分和 CC BY 4.0 许可，中文不进入此实验。

```sh
uv pip install --python .venv/bin/python -r Tools/AcousticBaseline/requirements-pretrained.txt
.venv/bin/hf download ntu-spml/distilhubert \
  README.md config.json preprocessor_config.json model.safetensors \
  --revision fa87d96265d6b7af66e112faff6ff44df419cec9 --local-dir .cache/pretrained/distilhubert
cp Tools/AcousticBaseline/distilhubert-resource.json .cache/pretrained/distilhubert/resource.json
.venv/bin/python Tools/AcousticBaseline/pretrained_features.py \
  --output .cache/distilhubert-frozen-v1 --device mps
.venv/bin/python Tools/AcousticBaseline/train_pretrained.py \
  --features .cache/distilhubert-frozen-v1 --output build/models/distilhubert-frozen-v1 \
  --plan Tools/AcousticBaseline/distilhubert-frozen-plan.json
```

已有特征或训练输出时换新目录，工具拒绝覆盖历史实验。CPU 提取可指定 `--device cpu`；缺少可用 GPU 时不会默默改变后端。依赖为可选研究环境，未安装时默认单元测试会跳过预训练测试模块。

每次处理中央 4 秒，左右各取最多 1 秒上下文；卷积步长为 20ms、感受野为 25ms。作者配置关闭输入零均值归一化，但第一层卷积的 group norm 和双向注意力均使用完整窗口。输出不是因果特征；会话末尾补零需要已知 EOF。提取结果逐帧记录必需的源音频结束时间，不能将特征计算耗时当作在线决策延迟。

20ms 训练帧仅在对应两帧原始 10ms 标签相同且有效时参与损失，边界冲突和不足 20ms 的尾部不训练。评估将概率复制回原 10ms 网格，保持原事件分母与保护掩码。类别仍为原五类，零正例的 `er/erm` 不算已验证能力。均值、方差、类别权重只由训练集计算；分类头按固定种子与 12×100 步训练。开发集交叉熵最小的三个检查点再比较事件覆盖与正常词衰减，在正常词衰减区间代理值 ≤1/小时下优先有效事件数，平手取较低交叉熵，再取较高阈值。试验集不参与选择；不存在满足代理约束的点时不选择工作点。

增益评分继续使用原 C++ 核心、连续三帧确认、-18dB 和 100ms 缓冲，但**人为假设每帧概率立即可用，仅计算离线质量参照**。报告明确标为 `OFFLINE`，另外记录真实源上下文需求；这些结果不代表可在播放期限内产生，也不是严格流式效果的数学上界。冻结表征对照若失败，只能排除本配置，不能替代完整微调实验。模型不会接入实机；人工复核和中英文正式验收仍待完成。

本轮结果：第 12 轮线性头在阈值 0.5 下，开发/试验的离线有效事件为 19/85、22/98；正常词衰减区间代理值为 735.63/575.75 次每小时。按开发集低衰减约束选出的阈值 0.995 有效覆盖为零，试验集仍有 31.375ms 正常词衰减。真实源上下文等待中位数约 2,995ms、最大 4,995ms。更高检出与部分风险区间的改善支持继续微调编码器，没有改变 S1 未通过的状态。

完整训练记录与三个开发检查点在 `build/models/distilhubert-frozen-v1/report.json`；与旧模型对照、54 项来源摘要核验及真实单帧重算在 `build/reports/distilhubert-frozen-comparison.json`，核验脚本为同目录 `distilhubert-frozen-compare.py`。分类头训练仅约 5.68 秒，仍在下降的开发损失不构成已充分收敛的证据；下一轮需检查收敛并做编码器微调。26 项 Python 测试通过，用户人工复核继续延期。

## 分类头收敛与编码器微调

`distilhubert-head-convergence-plan.json` 只把冻结分类头的更新预算从 12 轮扩到 100 轮；相同种子、抽样、损失、优化器和特征下，前 12 轮的损失与第 12 轮权重精确复现。最佳开发损失在第 52 轮为 0.43502（原 0.55835），到第 100 轮为 0.44575。开发集交叉熵最好的三个检查点在既定阈值范围内均没有 ≤1 次/小时正常词衰减区间的工作点，因此该实验没有选定过滤阈值，也未运行试验会话。初始化后续微调时只按开发交叉熵选权重，不将初始化等同于工作点通过。

`distilhubert-finetune-plan.json` 固定下一项离线实验：冻结底层 waveform convolution，更新 feature projection、位置卷积、两层 Transformer 和分类头。保留原五类标签、配对标签规则、均值/标准差与类别权重；MPS float32，原作者 Transformer dropout，未额外增加数据增强。训练从完整的 4 秒中央区间随机抽取，左右各有 1 秒上下文，且至少一半中央标签有效。训练不补零，开发/试验沿用全会话提取规则。

```sh
.venv/bin/python Tools/AcousticBaseline/train_pretrained.py \
  --features .cache/distilhubert-frozen-v1 --output build/models/distilhubert-head-convergence-v1 \
  --plan Tools/AcousticBaseline/distilhubert-head-convergence-plan.json
.venv/bin/python Tools/AcousticBaseline/finetune_pretrained.py \
  --output build/models/distilhubert-finetuned-v1
```

微调最多 20×100 步、每批 4 段。编码器/分类头学习率分别为 1e-5/1e-4，前 100 步预热；开发交叉熵按绝对改善 0.002 判断平台期，连续 3 次未改善则学习率减半（最低为初值的 1/32），连续 6 轮未达到该改善量则停止。保留检查点和开发历史，最终将最低开发损失的三个检查点送入同一离线增益评分；试验会话不参与训练、停止或选择。没有安全工作点时仍可用最低开发损失检查点进行明确标记的试验诊断，但不启用任何阈值。

这些实验仍依赖秒级未来上下文，不能作为低延迟证据。没有人工复核时，只报告弱标签诊断；检查点源码、输入摘要、抽样摘要与底层卷积是否保持原权重都需要核验。

本轮微调完成 20×100 步，第 16 轮开发损失最低（0.40625）。三个开发候选均无低误压工作点；该轮仅用于试验诊断。阈值 0.5 下，半时长覆盖为 74/85、67/98，扣除邻域正常/不确定衰减后为 13/85、27/98。阈值 0.995 下有效事件为 14/85、16/98，但两场均有 18 个正常词衰减区间（约 50.54/61.32 次每小时），分别有 6/10 个持续至少 100ms。多数正常衰减时间远离标签边界，后续需重点检查正常词困难负例和安全分类目标；未启用模型。

`build/models/distilhubert-finetuned-v1/report.json` 保存训练历史、抽样摘要、检查点及离线评分；`build/reports/distilhubert-finetuned-verification.json` 记录冻结卷积未变、上下文权重更新和实际 CPU/MPS 一致性；`build/reports/distilhubert-boundary-diagnosis.json` 区分标签重叠、40ms 边界邻域及更远的正常词衰减。相应核验脚本位于同一报告目录。28 项 Python 测试通过，原模型与中文待审表保持不变。

## 主分类目标与困难负例对照

`distilhubert-safety-head-plan.json` 固定三组离线分类头：原五类、三类（正常语音/非语音或不确定/填充音）、三类加困难正常词损失权重。共用第 16 轮微调编码器，冻结其权重并缓存相同特征；每组随机初始化线性头，使用相同种子、100×100 步、每批 4,096 帧和逐项相同的随机样本索引。三组均保持填充音帧权重为 4，避免类别合并顺带改变正例成本。均值/方差只由本轮训练特征计算，三组共享。

三类标签在原 20ms 配对标签上合并 `um/uh/er_or_erm`；不恢复被排除的边界帧、不改变原事件或正常/不确定声音掩码。重新训练主分类头，没有直接相加旧 softmax。原五类模型保留为子类参考；三类实验不能单独兑现词库子类开关，也不会替换产品默认模型。

困难负例只从八场训练录音中挖掘：原标签和正常词掩码在两个 10ms 帧内均为正常、无不确定标记、距任意目标事件至少约 200ms，且原第 16 轮五类分类器连续至少 60ms 以 ≥0.5 概率误判为填充音。候选按原弱标签定义，不作为新增人工真值。仅第三组将这些样本的损失乘以 4，按加权分母归一化；不改变采样、不额外复制开发或试验帧。每场候选的 20ms 帧索引和摘要保存在模型目录。

```sh
.venv/bin/python Tools/AcousticBaseline/cache_finetuned_features.py \
  --output .cache/distilhubert-finetuned-v1
.venv/bin/python Tools/AcousticBaseline/train_safety_heads.py \
  --output build/models/distilhubert-safety-heads-v1
```

各组仅在自己的开发交叉熵最优三个检查点内按相同事件/保护约束选择；不同类别数的交叉熵不直接横比。三组开发选择全部完成后才统一运行试验诊断。采用原反事实立即可用的离线评分，实际编码器仍依赖秒级未来上下文。所有旧实验源码快照与报告保留；共享 `LinearHead`/`offline_report` 增加可显式指定的类别数，原五类调用保持默认行为。

本轮共挖掘 4,961 帧困难正常词（99.22 秒）。三组采样逐项一致、标准化统计相同，每组均无满足开发保护约束的工作点。阈值 0.995 下，五类/三类/三类加权的开发有效事件为 3/4/0，试验为 2/3/2；三类加权的正常词衰减区间代理值仍为 5.62/10.22 次每小时。阈值 0.9 时，加权降低了两场正常衰减时长，但试验有效事件从 29 降为 25，尚无稳定优势。不得据此启用任何头或阈值。

`build/models/distilhubert-safety-heads-v1/report.json` 保存三个训练过程、开发检查点、试验诊断和候选索引；`build/reports/distilhubert-safety-heads-verification.json` 保存 351 项来源核验及全量概率重算，核验脚本在同目录。31 项 Python 测试通过，中文复核表未变。后续优先验证数据覆盖和预训练域差异，避免继续仅围绕同一特征做类别/损失微调。三类合并不补足缺失的语言或子类训练证据。

## WavLM Base+ 冻结表征对照

`wavlm-frozen-plan.json` 固定 [WavLM Base+ 作者权重](https://huggingface.co/microsoft/wavlm-base-plus/tree/4c66d4806a428f2e922ccfa1a962776e232d487b)。模型卡的 License 链接指向 UniSpeech 的 **CC BY-SA 3.0**；本轮保存了对应 [固定版本许可](https://github.com/microsoft/UniSpeech/blob/8f8cbd22d352fc59dfd5bf19de979b05bb5c7938/LICENSE)，没有依据其他代码仓库的许可推断权重许可。资源摘要和署名保存在 `wavlm-base-plus-resource.json`，原编码器不修改，另训 Hearlo 线性分类头；模型不进入产品安装包。

```sh
.venv/bin/hf download microsoft/wavlm-base-plus \
  README.md config.json preprocessor_config.json pytorch_model.bin \
  --revision 4c66d4806a428f2e922ccfa1a962776e232d487b --local-dir .cache/pretrained/wavlm-base-plus
curl -fL https://raw.githubusercontent.com/microsoft/UniSpeech/8f8cbd22d352fc59dfd5bf19de979b05bb5c7938/LICENSE \
  -o .cache/pretrained/wavlm-base-plus/LICENSE
cp Tools/AcousticBaseline/wavlm-base-plus-resource.json .cache/pretrained/wavlm-base-plus/resource.json
.venv/bin/python Tools/AcousticBaseline/pretrained_features.py \
  --model .cache/pretrained/wavlm-base-plus --output .cache/wavlm-frozen-v1 --device mps
.venv/bin/python Tools/AcousticBaseline/train_pretrained.py \
  --features .cache/wavlm-frozen-v1 --output build/models/wavlm-frozen-v1 \
  --plan Tools/AcousticBaseline/wavlm-frozen-plan.json
```

编码器共 94,381,936 参数，最终层输出仍为 768 维。沿用 DistilHuBERT 100 轮对照的 AMI v3 划分、窗口坐标、五类标签、训练抽样、归一化方法、优化器与阈值；均值/方差由新的训练特征计算。两种模型的结构、预训练目标与语料都不同，这个实验不单独证明语料域差异的影响。开发选择失败时，按预先固定的规则使用最低开发交叉熵检查点进行试验诊断，不从试验结果选择模型或阈值。

共享加载器改为依据已固定的本地配置选择编码器，并检查全部参数成功加载；读取 PyTorch 文件时使用 `weights_only=True`。默认 DistilHuBERT 路径和训练选择逻辑保持兼容。改动前源码保存在 `build/research/wavlm-base-plus-v1/source-before/`；旧报告中的原始源码摘要描述历史版本，不能用当前修改后的文件冒充该版本。

实际权重探针见 `build/research/wavlm-base-plus-v1/encoder-probe.json`：6.005 秒真实公开音频窗口，预热且输入已在设备上，CPU/MPS 编码 P95 约 152.91/72.56ms，最大特征差 6.25e-5。替换最后一秒会改变前两秒输出，确认仍为非因果。新加载器对原 DistilHuBERT 三场各三个窗口的特征完全复现。上述耗时不含上下文等待、音频路由或传输，不能解释为整机延迟。

本轮分类头完成 100×100 步，约 50.12 秒。最佳开发损失在第 94 轮，为 0.36775；第 94/67/75 轮三个候选均无满足正常词衰减区间 ≤1/小时的工作点。第 94 轮诊断在阈值 0.7 下，开发/试验有效事件为 29/85、32/98，正常词衰减为 13.397/9.624 秒；充分训练的 DistilHuBERT 冻结头在相同阈值为 21/85、25/98 和 15.360/12.015 秒。部分区间有改善，但第 94 轮在阈值 0.995 时有效事件仅 0/85、2/98，衰减区间代理仍为 8.42/23.85 次每小时，未选定或启用工作点。实际未来音频需求中位数约 2,995ms、最大 4,995ms；S1 未通过。

训练报告为 `build/models/wavlm-frozen-v1/report.json`。运行 `.venv/bin/python build/research/wavlm-base-plus-v1/verify.py` 可复核本轮结果；`verification.json` 记录 238 项来源摘要、10 场共 30 个窗口特征精确复现、训练集标准化核验、原标签/保护掩码/上下文坐标不变，以及两场全部概率和八个阈值的原生增益评分精确复现。CPU/MPS 另抽查 400 个 20ms 帧，分类和八个阈值判断差异均为零，最大概率差 1.57e-5。31 项 Python 测试通过，中文复核表摘要不变。后续上下文层微调结果见下节，仍未进行实时集成。

## WavLM 上下文层微调

`wavlm-finetune-plan.json` 固定权重摘要和上一轮报告摘要，从最低开发损失的第 94 轮分类头初始化；不从试验成绩选择初始化或训练参数。冻结 waveform convolution 和 masked-spec embedding，更新 90,180,720 个编码器参数（feature projection、位置卷积及十二层 Transformer）和 3,845 参数分类头。均值/方差和类别权重保持冻结实验的训练集统计。

```sh
.venv/bin/python Tools/AcousticBaseline/finetune_pretrained.py \
  --plan Tools/AcousticBaseline/wavlm-finetune-plan.json \
  --model .cache/pretrained/wavlm-base-plus \
  --head build/models/wavlm-frozen-v1 --features .cache/wavlm-frozen-v1 \
  --output build/models/wavlm-finetuned-v1
```

沿用完整四秒中央窗口、左右各一秒、至少一半有效标签的 2,543 个训练候选。种子 24、每批四段、最多 20×100 步，编码器/分类头学习率 1e-5/1e-4，预热 100 步、梯度范数上限 1、开发平台期减半学习率、连续六轮无足够改善时早停。显式关闭 WavLM 作者配置中的 SpecAugment，保留作者 dropout 与 layerdrop；这是实验配置修改，原始权重和许可文件不修改。微调权重的来源继续记录 CC BY-SA 3.0 与作者署名，仅作本地研究。

共享训练脚本增加权重文件名、SpecAugment 显式配置，以及初始化头/特征缓存/编码器资源一致性检查；原 DistilHuBERT 默认调用兼容。修改前版本保存在 `build/research/wavlm-finetuned-v1/source-before/`。32 项 Python 测试通过，包括 WavLM 优化步骤确实更新上下文层而不更新卷积的检查。真实权重的三步 MPS 试跑也验证了十个冻结参数张量不变、卷积无梯度、分类头和投影发生更新；试跑未保存训练权重，正式训练从原始初始化重新开始。

训练在第 13 轮按开发平台期规则早停，含开发推理与检查点保存约 1,293.26 秒；部分训练期间存在其他 CPU 构建任务，不作为独立训练性能基准。第 7 轮开发交叉熵最低，为 0.32352；第 7/12/13 轮候选均无满足正常词衰减区间 ≤1/小时的工作点。因此第 7 轮只用于预定试验诊断，未选定或启用过滤阈值。

| 第 7 轮，离线弱标签诊断 | 开发 ES2006a | 试验 ES2002a |
|---|---:|---:|
| 阈值 0.5，至少半时长降低 ≥6dB | 75/85 | 72/98 |
| 阈值 0.5，邻域保护通过后的有效事件 | 12/85 | 22/98 |
| 阈值 0.5，正常词衰减累计时长 | 15.617 秒 | 14.448 秒 |
| 阈值 0.995，有效事件 | 16/85 | 22/98 |
| 阈值 0.995，正常词衰减区间代理/小时 | 64.58 | 98.80 |

半时长检出提高并未转化为安全覆盖：阈值 0.5 有 63/50 个事件因邻域保护失败而被排除；正常词衰减中有 9.819/9.433 秒落在目标及其 40ms 边界以外。阈值 0.995 仍分别有 7/10 个持续至少 100ms 的正常词衰减区间，不能将全部失败解释为细小边界差异。以上不是人工明显误伤次数，原词时间戳仍未复核。

`build/models/wavlm-finetuned-v1/report.json` 保存训练、候选和试验结果；`build/research/wavlm-finetuned-v1/verification.json` 记录 152 项来源摘要、十三份检查点、十个冻结参数张量不变、十二层上下文权重更新、抽样重现，以及两场全量概率与八个阈值增益评分精确复现。CPU/MPS 的六段抽样共 849 帧，最大概率差 1.31e-5，分类及阈值判断均无差异；中文复核表摘要不变。

仍使用反事实立即可用的离线概率，实际未来上下文中位数 2,995ms、最大 4,995ms。本轮只排除这一固定训练和候选选择设置，不否定全部预训练路线；候选选择限制的后续核验见下节，仍需针对正常词混淆和边界做受控对照。模型未接入实机，S1 与物理延迟验收保持未通过。

## 全部检查点的事件级评估

`evaluate_pretrained_checkpoints.py` 读取固定评估计划，对已保存的全部微调检查点重新提取开发会话特征并运行原生增益评分。它不重新训练、不读取试验会话音频、不改变原阈值扫描，输出目录存在时拒绝覆盖。原开发交叉熵重新核对，已评估检查点的完整概率、上下文和逐事件结果必须精确复现。

```sh
.venv/bin/python Tools/AcousticBaseline/evaluate_pretrained_checkpoints.py \
  --plan build/research/wavlm-all-checkpoints-v1/plan.json \
  --output build/research/wavlm-all-checkpoints-v1/evaluation
```

本轮计划固定 WavLM 微调第 1–13 轮和原八个阈值，只使用 ES2006a。候选必须同时满足暂定干净有效覆盖 ≥70%、正常词衰减区间代理 ≤1/小时；满足后按覆盖、正常词衰减时长、开发交叉熵、阈值依次排序。零覆盖的安全候选不能通过这一联合条件。报告另保存覆盖与衰减区间代理的非支配点，便于比较折中，但不将这些点自动设为产品阈值。

这属于训练完成后的开发集诊断，不是新盲测。均沿用秒级未来上下文和反事实立即可用的概率。36 项 Python 测试通过，其中四项验证零覆盖拒绝、覆盖与误压联合判断、允许较高交叉熵候选胜出及折中点计算；历史模型输出目录防覆盖检查通过。

13 个检查点 × 8 个阈值的 104 个组合全部评估完毕，没有同时满足两个代理条件的工作点。原第 7/12/13 轮的全部概率、混淆矩阵、上下文和八阈值逐事件结果精确复现。数据与模型许可、署名沿用上节的 AMI CC BY 4.0 和 WavLM CC BY-SA 3.0；未导出新模型或分发音频。

| 开发集诊断点，均未启用 | 有效事件 / 85 | 正常词衰减区间代理/小时 | 正常词累计衰减 |
|---|---:|---:|---:|
| 原三个低交叉熵候选中的最大覆盖：第 7 轮、0.95 | 26（30.6%） | 165.66 | 5.448 秒 |
| 相同覆盖、更低误压：第 1 轮、0.8 | 26（30.6%） | 39.31 | 1.939 秒 |
| 全部检查点中的最大覆盖：第 2 轮、0.99 | 33（38.8%） | 78.62 | 4.163 秒 |
| 唯一满足区间代理约束的检查点：第 1 轮、0.99/0.995 | 0 | 0 | 7.125 毫秒 |

只保留低交叉熵候选确实会错过较好的折中，但在这批检查点和固定阈值中，改选候选仍不足以满足覆盖/保护要求。最后一行的零值只表示没有持续至少 10ms 的正常词衰减区间，不代表完全没有衰减，更不是人工零误伤证明。此点半时长覆盖只有 1/85，邻域保护通过后为零。没有合格开发点，因此本轮没有重新评估试验会话或启用阈值。

完整报告为 `build/research/wavlm-all-checkpoints-v1/evaluation/report.json`，保存全部组合及覆盖/风险折中点。`verification.json` 核验 40 项计划/源码摘要、十三份权重、全部概率的形状和归一化、原时间坐标、混淆矩阵、事件计数及联合条件。每轮分别抽取首/中/末窗口，在实际 CPU 权重上重算，共 5,421 个 20ms 帧；与 MPS 保存结果的最大概率差 1.81e-5，分类和八个阈值的单帧判断均无差异。验证协议与脚本为同目录 `verification-plan.json`、`verify.py`；中文复核表未变。

这一结果排除了“仅因遗漏其他已保存检查点而未达标”的解释，范围限于本次固定扫描；不证明其他阈值、训练或架构全部无效。下一步应改进训练证据或正常词/目标边界的区分，不能把再次挑选同一批检查点当作新的效果进展。仍需严格流式、中文、人工语义及物理延迟验收。

## 连续确认时长对照

`confirmation_replay.py` 复用原 `decisions` 和 C++ 增益核心，额外按此前累计的连续正例帧数筛选区间。原公共渲染代码、默认三帧策略及历史来源摘要保持不变。用第 7 轮最低开发交叉熵模型和全检查点扫描中覆盖最高的第 2 轮，固定原八阈值与 30/60/100/150/200ms 连续确认，共 80 个开发组合。选择依据仅来自开发集，未使用试验会话成绩。

```sh
.venv/bin/python Tools/AcousticBaseline/confirmation_replay.py \
  --plan build/research/wavlm-persistence-v1/plan.json \
  --output build/research/wavlm-persistence-v1/evaluation
```

确认时长可以超过事件开始后的 100ms，但播放缓冲始终为 100ms：确认较晚时放弃已播放的开头，仅处理仍在缓冲中的部分。它不会延长声音等待、补播开头或改变样本数量。概率仍来自依赖秒级未来的离线 WavLM；本轮只检验决策规则，不能据此声称模型具备实时能力。

| 第 2 轮，同阈值配对 | 至少半时长降低 ≥6dB | 邻域保护通过后的有效事件 | 正常词衰减区间 ≥10ms | 正常词衰减时长 |
|---|---:|---:|---:|---:|
| 阈值 0.98，确认 30ms | 53/85 | 29/85 | 39（109.50/小时） | 5.390 秒 |
| 阈值 0.98，确认 150ms | 47/85 | 35/85 | 19（53.35/小时） | 3.752 秒 |
| 阈值 0.995，确认 30ms | 37/85 | 28/85 | 21（58.96/小时） | 3.182 秒 |
| 阈值 0.995，确认 200ms | 24/85 | 19/85 | 10（28.08/小时） | 1.873 秒 |

延长确认减少了一部分正常词衰减，但也损失目标覆盖。整轮最高有效事件为 35/85（41.2%）；最低正常词衰减区间代理仍为 28.08/小时，没有同时满足 ≥70% 覆盖及 ≤1/小时代理约束的配置。以上不是人工语义误伤率。没有选定参数、重新评估试验会话或改变默认规则；本轮结果不支持继续扩大同一网格直到碰到一个通过点。

41 项 Python 测试通过，包含短误检拒绝、连续性中断、保留 300ms 目标至少半时长、迟到结果不修改已播放音频及默认策略兼容。原两个检查点的 16 组默认评分和逐事件结果精确复现。`verification.json` 核对 15 项来源摘要、80 组事件计数及联合条件，另检查 450 个逐段截断前缀；四组完整原生增益对照确认延长确认未增加任何采样点的衰减，并精确复现评分。该增益比较的范围是记录的四组，不是全部配置的形式化证明。

报告、固定计划与核验脚本位于 `build/research/wavlm-persistence-v1/`。沿用 AMI CC BY 4.0 与 WavLM CC BY-SA 3.0 来源署名，未新增训练或音频导入，中文人工复核表保持不变。当前证据表明，所选模型的保护缺口不只是短暂抖动；后续需改变训练覆盖或正常词/目标边界的监督，仍不进入实机部署。

## 因果性与播放

- 16kHz 单声道分析，20ms 尾随窗、10ms 步长、40 维 log-Mel。标准化统计仅来自训练集，没有整段音频均值或未来上下文。
- 5 层因果残差卷积，历史范围为 63 帧，右侧上下文为 0。已完成 64,709 与 996,101 参数的对照；当前两者均未通过效果门槛，正式模型规模与结构尚未定型。
- 类别为正常语音、非语音/不确定、`um`、`uh`、`er/erm`。原始 softmax 数值不是已经校准的置信度。
- 首 620ms 只积累历史并原声旁路，不让播放等待历史填满。随后要求连续 3 帧为高分填充音才发布有结束时间的区间；预测不延伸到尚未采集的音频。
- 100ms 固定缓冲，5ms 攻击、10ms 释放、目标 -18dB。迟到区间由真正的 C++ 核心裁剪或拒绝；重复区间取更低增益，停止预测后自动恢复原声。
- `replay.py` 的语料评分仍使用 16kHz 分析时间线和 5ms 回调步长。另有下述 48kHz 前端串联验证；它不替换已有评分报告，也不构成 XPC、真实设备和声学延迟证据。

`model.json` 固定数据摘要、源代码摘要、随机种子、类别计数、依赖版本、模型摘要和 ONNX 数值一致性误差。导出采用 [PyTorch ONNX 接口](https://docs.pytorch.org/docs/2.14/onnx.html)，推理由 [ONNX Runtime CPU](https://onnxruntime.ai/docs/get-started/with-python.html) 单线程运行。Python、PyTorch 和 NumPy 仅用于实验，不加入产品运行进程。

## 原生特征一致性

`AudioCore/LogMelFeatures.cpp` 将上述特征定义实现为单工作线程持有的 C++ 组件：16kHz 单声道、320 点 Hann 窗、160 点步长、512 点 DFT、60–7600Hz 的 40 个 Mel 滤波器和 `1e-8` 能量下限。使用 [Apple Accelerate 复数 DFT](https://developer.apple.com/documentation/accelerate/vdsp_dft_executed)，在构造时准备变换与系数，处理时使用固定缓冲。复数 DFT 不使用实数 DFT 接口的双倍幅度约定；窗口乘法及频谱舍入对应当前 NumPy 2.2.6 的 float32/complex64 基线。

输入可以分成任意大小的块，每收齐 160 个样本才输出一行；不补未来样本或结束尾部。容量不足不消费输入；分析断点需调用 `reset()` 清除上一段历史和未满步长。它通过研究 C ABI 和 `native_features.py` 验证，尚未接入探针或独立 Detector，原 `replay.py` 保留 Python 特征基线。

```sh
cmake -S . -B build/local -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build/local --target HearloReplayCore log-mel-features-tests --parallel 4
ctest --test-dir build/local -R '^log-mel-features$' --output-on-failure
.venv/bin/python Tools/AcousticBaseline/verify-native-features.py \
  --report build/reports/native-features-new.json
```

两场完整公开录音共 255,698 行特征，与冻结数据的最大绝对误差为 `1.91e-6`。在均匀采样及候选事件起点/中点/终点选出的开发集 423 个、试验集 469 个窗口上，两种 TCN 的 ONNX 概率最大差异为 `2.39e-7`；分类及 8 个阈值的单帧判断均未改变。这是抽样推理一致性，不是所有决策、实时截止时间或检测质量验收。数值报告与来源摘要保存在 `build/reports/native-features.json`。

Debug 全部 7 项 CTest、20 项 Python 测试通过；新增 C++ 测试另通过 RelWithDebInfo 和 ASan/UBSan。覆盖静音/脉冲/不同频率与幅度、逐样本与不规则分块、容量失败重试、重置、未来扰动及 44.1/48kHz 分析串联。中文复核表未改动，模型和效果门槛状态不变。

## 评分解释

实际增益达到或低于 -6dB 的样本计入衰减时长。长目标至少一半被衰减、且其前后 200ms 内没有正常词语或已标为不确定的声音被衰减，才记为“暂定干净命中”。此处 200ms 是实验邻域检查，不代替主观盲听。报告单列 `uncertain_audio_attenuated_seconds`，不把它直接计作正常词语或人工确认的语义误伤。读取旧数据时，`uncertain_annotation_mask_available=false` 表示缺少这项检查依据，不能解释为已证明没有不确定声音。

报告同时给出正常词语被压低的秒数，以及持续至少 10ms 的重叠区间数；按有转录覆盖的时长换算频率。这是信号级风险指标，不能直接称为 PRD 的“可感知语义误伤次数”。未标注区间的衰减另行报告，不当作正确结果。

阈值扫描仅用于展示取舍，不自动选择或启用任何阈值。当前模型的覆盖与正常语音保护不能同时达标。后续优先复核标签、扩充训练与困难负例、校准类别和边界，再考虑架构与规模调整；S1 未通过前不接入用户会议。

## 44.1/48kHz 分析前端

`AudioCore/RateConverter.cpp` 从原捕获转换器扩展而来，复用一套多相 FIR 处理 44.1kHz ↔ 48kHz 双向转换。捕获时将输入转换为统一的 48kHz 播放时间线；输出时可转换到 44.1kHz。单声道/双声道分别保留，输入输出采样率相同时逐样本复制。转换使用 160/147 或 147/160 整数比、每相 193 点 FIR、20kHz 截止频率与 Blackman–Harris 窗，固定历史缓冲并在构造时预计算系数。[多相重采样原理](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.upfirdn.html)

44.1kHz 转换的群延迟为 96 个输入帧，约 2.177ms。第 `m` 个转换样本的原始中心坐标为 `m*147/160 - 96`，只有已收到的输入参与计算，不补未来样本或结束尾部。每收到 441 个输入帧精确产出 480 个播放帧，零长度和不规则分块不改变相位。转换器由单个工作线程持有；格式切换时需要同时重建捕获转换器、重置分析/特征与播放时间线，设备切换流程尚未接入。

48kHz → 44.1kHz 输出转换的中心坐标为 `m*160/147 - 96`，增加 2ms 滤波延迟，每 480 个输入帧产出 441 个输出帧。下采样有些输入帧不产生输出，仍必须推进历史与相位；容量预测允许返回 0，容量不足时不消费输入。增益先作用于统一的 48kHz 时间线，再做输出转换，检测坐标不因输出采样率而改写。

`rate-converter` 测试涵盖四种输入/输出组合，验证固定 100ms 缓冲加滤波延迟后的解析波形、20dB 增益平台、有限 FIR 支撑区间、声道隔离、不规则分块及重置。双向转换在 100Hz/1kHz/6kHz/12kHz/18kHz 的稳态相对 RMS 误差小于 1e-4，22kHz 测试信号的残留幅度比也低于该值；这些是选定频点的软件证据。扩展前保存了生成随机信号的捕获输出摘要，Debug/RelWithDebInfo 共 8 个回归案例逐字节相同。旧 Debug 二进制摘要未留存，该限制已写入对照报告。

`AudioCore/AnalysisResampler.cpp` 将统一 48kHz 时间线的音频副本转换为 16kHz 单声道，播放链不使用分析样本。使用 193 点对称 FIR、7kHz 截止频率和 Blackman–Harris 窗；系数仅在构造时计算，流式处理使用固定数组，不分配内存、不加锁。[窗口法 FIR](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.firwin.html) · [Blackman–Harris 窗](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.windows.blackmanharris.html)

分析滤波群延迟为 96 个 48kHz 帧，即 2ms。输出第 `k` 个分析样本对应的播放中心坐标为 `3*k - 96`；半开检测区间的两端都按该关系换算，启动时负坐标截到 0，完全处于填零历史的区间丢弃。44.1kHz 捕获延迟已经体现在转换后的播放样本中，不能在此再次扣除。映射拒绝旧 `streamEpoch`、反向/空区间和超过已产出分析样本的索引；播放核心再检查是否已经过期。固定 100ms 播放缓冲不因分析滤波而增长。

`native_frontend.py` 的 `NativeRateConverter` 通过研究用 C ABI 调用同一转换器，`NativeCapture` 固定目标为 48kHz。`render_gain(..., sample_rate=48000)` 接受原始 48kHz 坐标，仍使用 5ms 攻击、10ms 释放。下面的验证在内存中生成双声道信号，按真实节奏运行捕获/分析转换、逐帧特征、现有 ONNX 和原声输出转换，然后离线生成 48kHz 增益。输出转换计时使用尚未衰减的 PCM；实际固定缓冲和增益后的双声道输出转换另由上述 C++ 测试验证。不打开音频设备：

```sh
cmake -S . -B build/local -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build/local --parallel 4
for hearlo_input_rate in 44100 48000; do
  for hearlo_output_rate in 44100 48000; do
    .venv/bin/python Tools/AcousticBaseline/verify-frontend.py --seconds 10 --pace realtime \
      --input-rate "$hearlo_input_rate" --output-rate "$hearlo_output_rate" \
      --report "build/reports/analysis-frontend-${hearlo_input_rate}-to-${hearlo_output_rate}.json"
  done
done
```

它只验证接口、因果时序与计算耗时。合成音不是语音质量评估集；已训练模型未包含此滤波前端，后续训练/验证须纳入相同前端及其频率响应。`filter_group_delay_ms` 仍表示捕获加分析支路的滤波延迟，`output_filter_delay_ms` 单独表示输出滤波延迟；分析滤波不位于播放路径。当前支持软件层连续 44.1/48kHz 输入/输出，经统一 48kHz 播放时间线；设备格式适配、时钟漂移、XPC 和物理输出均未验收。相反极性的双声道会在分析混音中抵消，播放仍保持原始声道；检测效果需要真实立体声语料验证。

另有 `AudioCore/AnalysisFeed.cpp` 的有界分析队列和实机探针工作线程验证，见 [S1 阶段记录](../../docs/v0.2/STAGE1_TODO.md)。每次分析断点生成新的 `generation`，通过 `sourceOrigin` 保留原始播放时间，旧分段映射失效。这个工作线程尚未加载本节模型；将来连接模型时必须同时重置特征和模型历史，不能把仅重置 FIR 当作完整识别状态重置。

`AudioCore/PlaybackFeed.cpp` 已将双向转换及固定播放缓冲接入独立播放线程，回调通过有界队列交换设备 PCM；分析副本来自归一化后的 48kHz 时间线。该探针仍不加载模型，当前实机为 48kHz，44.1kHz 设备验证仍待完成。播放线程调度、额外一个回调块的固定排队、欠载退出及生成测试音证据见 [S0 播放验证](../../docs/v0.2/STAGE0_TODO.md#播放工作线程与设备时间线)，不改变前述语料评分路径。

## 独立监督模型的英文迁移对照

`evaluate_filledpause.py` 评估 [CLASSLA 作者填充音模型](https://huggingface.co/classla/wav2vecbert2-filledPause/tree/de8def4ea3c32254a78a6bfdcb34a81ae13e5663)，固定 revision `de8def4ea3c32254a78a6bfdcb34a81ae13e5663`。模型卡标注 Apache-2.0，底座 `facebook/w2v-bert-2.0` 的固定模型卡标注 MIT；来源文件、署名及摘要在 `.cache/pretrained/classla-filledpause/resource.json`。作者使用人工标注的斯洛文尼亚语 ROG-Artur，语料源页面标注 CC BY-SA 4.0。本轮只使用未修改的作者权重，不导入其训练语料、不蒸馏或分发模型。

此对照检验独立监督模型能否改善英文开发会话上的填充音/正常语音区分。架构、预训练、语言与监督同时改变，不能把结果单独归因于人工标注，也不能据此推断中文效果。作者的事件命中仅要求部分重叠，不能直接与 Hearlo 的半时长弱化及邻域保护指标比较。

作者配置的 `right_max_position_embeddings=8` 只截断相对位置编码距离，不限制可见的未来帧。当前 Transformers 实现使用双向注意力掩码，Conformer 卷积也有右侧依赖；不能将该配置解释成 160ms 流式模型。实际权重中改变首窗最后一秒会使前两秒概率最多变化 `1.86e-4`，与非因果结构一致。

```sh
.venv/bin/python Tools/AcousticBaseline/evaluate_filledpause.py \
  --plan build/research/classla-filledpause-v1/plan.json \
  --output build/research/classla-filledpause-v1/evaluation
```

只读取 ES2006a 开发录音，保留作者二分类头，采用 float32/MPS/eager attention。沿用四秒中央片段和两侧各一秒的布局；SeamlessM4T 前端将两个 25ms、相隔 10ms 的特征堆叠成一个 20ms 输出，局部支持长度为 35ms。额外读取 15ms 以保证每个输出都有完整特征对，录音末尾只在离线实验中补零。逐窗归一化和双向模型仍依赖整个输入，实际源上下文单独记录。

二分类概率重复到原 10ms 网格，聚合填充音概率映射到检测器的正类位置，不声称能区分或开关 `um/uh/er` 子类。保留原连续三帧、-18dB、100ms 缓冲及 C++ 包络；不使用作者的短事件和首尾事件丢弃后处理。八个阈值及联合选择条件在推理前固定。评分人为移除模型未来等待，只用于离线质量诊断；未通过开发联合条件时不重新评估试验会话、不扩大阈值扫描。

2026-10-16 已完成整场 1,284.34 秒开发标签范围的回放。权重共 580,495,170 个参数、2,322,082,904 字节；下载时发生连接超时和分段响应截断，修正下载器后复用已完整写入的分段，最终 SHA-256 与作者 LFS 摘要 `ce45cba63a78291b87bc881efb999a5b6fa690c582a849bd0b146c77c0e07a00` 一致。失败日志和恢复记录保留在实验目录。

| 阈值，均未启用 | 至少半时长降低 ≥6dB / 85 | 邻域保护通过 / 85 | 正常词衰减区间代理/小时 | 正常词累计衰减 |
|---|---:|---:|---:|---:|
| 0.5 | 72 | 30 | 179.70 | 10.306 秒 |
| 0.95 | 57 | 47（55.3%） | 58.96 | 5.078 秒 |
| 0.98 | 45 | 41（48.2%） | 44.92 | 3.294 秒 |
| 0.99 / 0.995 | 0 | 0 | 0 | 0 |

八个固定阈值均未满足联合条件，未选择或启用模型，没有重跑试验会话或扩大阈值网格。最高有效覆盖从既有 WavLM 连续确认对照的 35/85 提高到 47/85；0.98 点的覆盖及正常词衰减也优于该 WavLM 最高覆盖点，但这仍是多次查看过的开发会话和弱标签。此会话预测的最大填充音概率为 0.984295，因此 0.99 以上的零衰减伴随零检出，不是安全可用的证据。不能据此单独归因于更好的标注，或把本模型作为已通过的蒸馏教师。

后验几何诊断显示，阈值 0.95 有 21 段 ≥10ms 正常词衰减，其中 14 段 ≥100ms；3.374 秒位于所有目标及其 40ms 边界之外。0.98 仍有 12 段 ≥100ms，边界之外累计 2.100 秒。仍需改进正常词混淆与重叠拒绝监督，不能只归因于微小边界误差。这些是相对原弱标签的信号代理，不是人工语义误伤次数。

实际源音频未来需求中位数为 3,005ms、最大 5,005ms；MPS 整场特征与推理工作约 119.09 秒，四秒中央片段调用 P95 约 531ms。这不是逐帧在线时延，模型也没有接入音频链路；离线评分移除了上述等待，不能作为 100ms 决策或 150ms 整机目标的通过证据。

44 项 Python 测试通过，覆盖真实前端帧数、掩码、分块/末尾坐标、二分类映射与未来归一化依赖。`verification.json` 核验 16 项计划/源码摘要、完整概率与时间网格、混淆矩阵及八组原生增益的全部评分和事件。首/中/末窗口共 417 个中央 20ms 帧的 CPU/MPS 最大概率差为 `5.96e-7`，分类和八阈值判断无差异；中文复核表未改变。报告为 `build/research/classla-filledpause-v1/evaluation/report.json`，验证和边界诊断在同一实验根目录；均未验证中文、人工听感或实机端到端延迟。S1 未通过。

## CLASSLA 英文保留原声分类头适配

`classla-head-adaptation-v1` 保持上一节的作者编码器和音频窗口不变，只适配原始 `1024→2` 分类头，共 2,050 个可训练参数。它检验斯洛文尼亚语训练的分类头是否没有充分利用编码器中的英文正常语音信息；不使用教师预测生成训练标签，也不把现有 AMI 弱标签提升为人工真值。

训练动作标签将原正常语音及非语音/不确定类映射为“保留原声”，原填充音类映射为“可弱化填充音”。“保留”是保守的处理动作，不表示其中一定没有填充音。先映射动作再配对 10ms 标签；两个动作一致且均未忽略时形成一个 20ms 训练样本，跨动作边界、忽略帧和不完整尾帧继续排除。原五类标签、目标事件及正常/不确定保护掩码保持不变，用于所有增益评分。

```sh
.venv/bin/python Tools/AcousticBaseline/cache_filledpause_features.py \
  --plan build/research/classla-head-adaptation-v1/plan.json
.venv/bin/python Tools/AcousticBaseline/adapt_filledpause_head.py \
  --plan build/research/classla-head-adaptation-v1/plan.json \
  --training-sources build/research/classla-head-adaptation-v1/training-sources.json
```

先在开发会话完整重提取特征，要求作者概率和源上下文与上轮逐项相等，再处理八场训练录音，不读取试验录音。缓存位于 `.cache/classla-head-adaptation-v1/`，作者分类头单独保存；新增目录存在时拒绝覆盖。分类头不增加特征归一化，以原始权重和偏置初始化，先复现全部八组原生增益评分，然后开始优化。

计划固定自然分布下的均匀训练帧采样和无类别加权交叉熵；种子 24、每批 4,096 帧、每轮 100 步、最多 30 轮，AdamW 初始学习率 `1e-4`、权重衰减 `0.01`、梯度范数上限 1。开发损失连续两轮未改善至少 `0.0005` 时学习率减半，连续六轮未改善时停止。第零轮及每一实际完成轮次都评估原八阈值；交叉熵只控制学习率和停止，不预先排除候选。联合条件仍为覆盖 ≥70% 且正常词区间代理 ≤1/小时。

八场训练录音共有 507,736 个有效 20ms 动作样本：478,128 个保留原声、29,608 个可弱化填充音，另排除 17,034 个不完整或不一致的帧对。正例约占 5.83%，不通过过采样或类别权重改变这个训练分布。

训练入口、测试与验证规则均在优化前固定。47 项 Python 测试通过，新增检查覆盖不确定标签的保留动作、忽略/边界/尾帧排除，以及初始化与更新不会改写作者头。开发概率/上下文完整精确复现，初始 CPU 分类头与作者概率最大差 `2.68e-7`，八组原生增益评分精确复现。九场冻结特征共 588,987 个 20ms 帧，提取工作约 747.87 秒；这不是实时部署耗时。

训练在第 24 轮按固定平台期规则停止，开发交叉熵从 0.091677 降到 0.080824。原头加 24 个适配检查点、各八阈值，共 200 个组合均无联合合格点。最高有效覆盖仍为 47/85；损失下降没有使覆盖和正常词保护同时过关。

| 开发诊断点，均未启用 | 半时长覆盖 / 85 | 邻域保护通过 / 85 | 正常词衰减区间代理/小时 | 正常词累计衰减 |
|---|---:|---:|---:|---:|
| 原头，第 0 轮，0.95 | 57 | 47（55.3%） | 58.96 | 5.078 秒 |
| 适配最高覆盖，第 1 轮，0.9 | 56 | 47（55.3%） | 61.77 | 5.002 秒 |
| 最低开发损失，第 24 轮，0.8 | 56 | 42（49.4%） | 67.39 | 5.090 秒 |
| 有非零覆盖时的最低区间代理，第 4 轮，0.95 | 11 | 11（12.9%） | 22.46 | 1.697 秒 |

所有满足 ≤1/小时区间代理条件的点，有效覆盖均为零。因此没有选定或启用阈值，没有读取试验会话，也没有扩展同一网格。结果只说明本次冻结编码器、保守动作标签和固定优化设置没有解决问题，不否定编码器适配或更可靠监督的价值；不将区间代理解释为人工语义误伤率。

`verification.json` 已精确重放全部 2,400 个优化步骤、9,830,400 个抽样索引、分类头检查点、损失及学习率/早停记录；全部 200 组概率和原生增益评分/事件也精确复现。作者分类头张量与 safetensors 原文件一致，编码器资源摘要未变。每场首/中/末共 27 个窗口、4,587 帧的实际 CPU 编码器与 MPS 特征最大差 `1.95e-5`，在预定容差内；这是抽样特征验证，不是整场跨设备增益验收。

训练报告位于 `build/models/classla-head-adaptation-v1/report.json`；固定计划、来源、测试和验证记录位于 `build/research/classla-head-adaptation-v1/`。中文复核表未改变，模型未接入实机；非因果上下文、中文及人工验收限制沿用上一节，S1 未通过。后续需补充正常语音与重叠拒绝的监督证据，避免将进一步选择同批检查点当作效果进展。

## 非词语占位符的标签隔离

2026-10-16 按正常词定位 CLASSLA 的错误时，发现 `ES2006a.D.words0` 内容为 `..`，却带有 `[0, 27.712]` 秒的时间区间。旧导入器把它当作普通词，影响正常语音掩码和说话人活动判断。AMI [官方转录说明](https://groups.inf.ed.ac.uk/ami/corpus/transcription.shtml)明确指出 `..` 是 ChannelTrans 的空话轮占位符，转录中曾出现未删除它的问题。这不能证明其整个时间区间实际无声。

`prepare.py` 现在将未标记为标点、带正时长、且文本不含字母或数字的词记录隔离：不把它作为正常词或说话人活动证据，相关混合音频训练帧设为忽略，并纳入不确定保护掩码。其他人的真实词标签、全部填充音事件及其边界仍保留；不将该范围改成静音或可靠填充音。普通 `mm-hmm`、数字和带撇号词保持原处理。

新标签副本为 `.cache/acoustic-expanded-v4/dataset.json`，本次只包含原八场训练及一场开发录音，未读取或重评试验会话。原 v3 数据、模型、概率、损失和实验报告保留；旧导入器已按原数据清单的摘要恢复保存。九场特征均精确相同，八场训练标签和所有掩码均精确相同。开发会话隔离 2,772 个 10ms 帧，其中仅 1,494 帧从正常掩码移除，其余仍有其他人的正常词。正常与不确定保护掩码的并集逐帧完全不变，85 个长事件分母不变。

固定作者概率和原八阈值经真实 C++ 核心重放，有效覆盖逐事件不变，最高仍为 47/85。阈值 0.95 的正常词累计衰减由 5.077625 秒修订为 4.143375 秒，不确定区间衰减由 1.424 秒变为 2.375375 秒；正常词连续区间仍为 21 个。由于有效标注时间变为 1,254.44 秒，该点区间代理为 60.27/小时，不能把较短的正常词衰减时长报告成模型改进。其他原八阈值也无联合合格点。

此前分类头的 200 点没有重新训练或逐点重评分。固定增益下，事件和保护并集不变意味着每个点的有效覆盖不变；所有点原本均低于 70%，因此标签修正仍不能使它们联合达标。原开发损失和误压代理继续属于 v3 数据，不冒充新标签上的结果。

对阈值 0.95 的剩余正常词衰减按词标签定位，同一样本若有多个正常词则均分归属，累计严格等于 4.143375 秒：

| 词标签 | 归属的衰减秒数 | 八场训练录音中的该词记录数 |
|---|---:|---:|
| `mm` | 1.373313 | 139 |
| `and` | 0.791375 | 505 |
| `so` | 0.582750 | 384 |
| `mm-hmm` | 0.431375 | 92 |
| `am` | 0.302750 | 2 |
| `yeah` | 0.227125 | 558 |

`mm` 与 `mm-hmm` 合占约 43.6%，不是没有出现在训练词表中的类别；`am` 则只有两个训练词记录。词记录数不代表独立声学变体数量，强制对齐时间范围也不等于实际音素边界。因此这份定位支持优先检验响应声负例的表征与适配、补充稀缺语境，不支持自动重标这些声音或宣称已确认语义误伤。

49 项 Python 测试通过，新增用例覆盖异常占位符隔离、其他说话人保护、目标事件保留和正常词兼容。复现入口为 `build/research/ami-nonlexical-audit-v1/run.py`，固定计划、原始来源、逐词明细和报告保存在同目录；`verify.py` 独立从 XML 重建九场正常掩码并核验八组原生增益与指标。研究未启用模型，中文复核表未变，S1 继续未通过。

## CLASSLA 最后两层适配对照

`classla-tail-adaptation-v1` 检验正常响应声区分能否通过更新声学表征得到改善。沿用修正后的 v4 八场训练、一场开发标签，前 22 层冻结，保留原四秒中央窗口及左右各一秒上下文。直接从真实作者模型第 23 层的输入截取完整窗口，保存 float32 冻结特征；不裁掉供最后两层注意力和卷积使用的上下文。初始化的最后两层与分类头直接复制作者权重，不沿用上一次适配分类头。

两个固定对照为：只训练 2,050 参数分类头；训练最后两个 Conformer 块和分类头，共 48,362,626 参数。前者复用已经验证的作者最终特征，后者使用冻结前缀和原结构的最后两层。两组使用相同窗口索引、动作标签、无类别加权交叉熵、AdamW 和分类头学习率。为控制变量，均关闭 dropout、LayerDrop 和 SpecAugment；`eval()` 不关闭可训练参数的梯度。

计划固定种子 24、20 轮、每轮 100 步、每批八个完整窗口。中央 200 个 20ms 帧中至少 100 帧有效，使用左右各 50 帧真实上下文，排除 EOF 补零的训练窗口。前 100 步线性预热，之后余弦衰减至初始学习率的 10%；分类头初始学习率 `1e-4`，适配层为 `1e-5`，权重衰减 `0.01`，梯度范数上限 1。不按开发损失提前停止，固定预算结束不代表已收敛。

两组均检查第零轮和全部完成轮次的原八阈值，预定共 336 个组合，覆盖和正常词区间代理门槛不变。开发集仅用于报告和候选选择，不从中抽取训练窗口，也不将后验词归属诊断变成新标签。分类头单独存储小检查点，适配组只保存最后两层和头，原 580M 模型文件保持不变。

```sh
.venv/bin/python Tools/AcousticBaseline/cache_filledpause_prefix.py \
  --plan build/research/classla-tail-adaptation-v1/plan.json
.venv/bin/python build/research/classla-tail-adaptation-v1/verify_prefix.py
.venv/bin/python Tools/AcousticBaseline/finetune_filledpause_tail.py \
  --plan build/research/classla-tail-adaptation-v1/plan.json \
  --training-sources build/research/classla-tail-adaptation-v1/training-sources.json --arm head_only
.venv/bin/python Tools/AcousticBaseline/finetune_filledpause_tail.py \
  --plan build/research/classla-tail-adaptation-v1/plan.json \
  --training-sources build/research/classla-tail-adaptation-v1/training-sources.json --arm tail_two
.venv/bin/python build/research/classla-tail-adaptation-v1/verify_training.py
.venv/bin/python build/research/classla-tail-adaptation-v1/compare_results.py
```

实际权重预检已通过：一个完整训练窗口的拆分 MPS logits 与原模型完全相等，CPU 最大差 `4.29e-6`；八窗口一批的实际反向传播可运行，预热后每步约 0.65 秒。该时间仅描述训练计算，不是在线延迟。54 项 Python 测试通过，涵盖拆分一致性、参数更新范围、两组标签/上下文一致性、固定学习率日程，以及整窗被隔离时开发损失仍正确处理。

九场共 2,949 个完整上下文窗口、882,954 个前缀帧已提取，工作约 798.54 秒；作者最终特征、概率、源上下文及拆分路径全部精确复现。独立 CPU 核验覆盖每场首/中/末共 27 个窗口、6,387 个上下文帧；前缀最大差 `2.57e-5`，直接模型与缓存前缀续算的概率最大差 `4.35e-6`，在事前固定容差内。缓存的适配层初始化张量与原模型完全一致。

训练可用窗口为 2,543 个，两组固定使用同样的 16,000 次抽样；有效动作帧计数均为保留原声 3,001,052、可弱化 188,455，与预期相同。两组各完成 20 轮。初始开发损失均为 0.090058，分类头组最终为 0.086933，最后两层组最终为 0.056398；固定预算结束不代表收敛。包括两组各自的原模型初始化，336 个组合均无联合合格点。

| 诊断点，非产品工作点 | 有效长事件 | 正常词衰减秒数 | 正常衰减区间代理/小时 |
|---|---:|---:|---:|
| 原模型，阈值 0.95 | 47/85 | 4.143375 | 60.27 |
| 仅分类头，适配后最高覆盖，第 3 轮/0.9 | 47/85 | 4.143375 | 60.27 |
| 最后两层加头，适配后最高覆盖，第 5 轮/0.9 | 45/85 | 3.339250 | 51.66 |

在各自有非零有效覆盖的适配点中，最低区间代理分别为 25.83/小时（22/85）和 2.87/小时（3/85）；满足 ≤1/小时代理约束的点均为零有效覆盖。表征适配降低了部分误压，但本配置没有解决覆盖与保护的联合要求，不继续靠扩大同批概率阈值网格选产品模型。

训练源文件、选择规则和验证协议均在优化前固定。完整核验重算两组共 42 份开发概率，最大差为 0；336 组实际原生增益评分及逐事件记录完全一致。相同采样、动作计数、学习率日程、实际更新的参数范围及候选选择均通过核对。24 个指定轮次的 CPU/MPS 窗口抽查最大概率差 `2.38e-7`，分类无变化；不声称精确重放每一步 MPS 优化。结果为两组的 `report.json`，独立核验为 `build/research/classla-tail-adaptation-v1/training-verification.json`。

事后定位仅用于解释结果，不增加阈值或选定模型：在上述各组最高覆盖诊断点，`mm/mm-hmm` 标签归属的正常词衰减从原模型/分类头组的 1.804688 秒降至两层适配组的 1.276875 秒，但有效事件也由 47 降至 45。这是重复查看开发集上的弱标签分摊，不是人类确认的响应声误伤，也不是匹配覆盖率下的整体质量改善证明。三组增益重放与总正常衰减守恒检查通过，记录为同目录 `comparison.json`。

模型仍依赖秒级未来上下文，这次是离线质量研究。不会因缓存缩短实验耗时而获得实时部署资格；中文、人工标签、实机与最终盲测均未验证，S1 保持未通过。

## 正常词交界帧的训练冲突修正

2026-10-16 发现 v4 有少量填充音正例帧同时落在正常词保护掩码内：八场训练合计 214 个 10ms 帧，开发集 20 帧；其中分别有 94/10 个 20ms 配对仍被用于正例训练。导入器按活动说话人数排除跨人重叠，却未排除同一说话人的词区间重叠或量化后共用一帧的边界。这与“正常词必须保留”的训练动作冲突，不能作为已确认可弱化样本。

当前导入器将剩余的正常词重叠正例设为不确定/保留原声。新增两条回归用例分别覆盖同一说话人实际标注重叠和相邻词共用一个 10ms 帧；两条在旧实现失败，修正后全部 56 项 Python 测试通过。原始目标事件、正常/不确定保护掩码与忽略范围不改动，未声称修正声学边界。

新建 `.cache/acoustic-expanded-v5/`，保留八场训练与一场开发，未读取试验会话。逐场从原 XML 重建旧/新标签，确认只改变上述 234 帧；九场特征、事件、保护掩码和忽略范围完全相同，正例与正常保护冲突归零。重新打开全部数据文件及核对 21 项来源摘要通过。脚本、旧解析器与测试快照、失败/成功测试日志及独立核对记录在 `build/research/ami-normal-conflict-v1/`。

本轮 CLASSLA 两组适配仍使用冻结的 v4 标签，其模型和实验记录均不变，没有用 v5 重新训练。对任意固定增益，原有效覆盖和正常衰减区间代理因事件、保护掩码及评估分母不变而保持一致；目标帧衰减累计量可能变化，因此不把旧评分整份重命名为 v5。该修正消除了训练动作矛盾，没有证明填充音效果改善或解释整体质量缺口。

## 原生流式表征与细粒度判断

`build/research/nemotron-encoder-v1/` 检验另一条路径：直接使用已有 Nemotron 3.5 的缓存式声学输出，不等待 RNNT 完整词确认。权重、语言提示、Metal 后端和固定上游运行时沿用 [原生 ASR 对照](../DetectorReplay/README.md#nemotron-原生流式对照)；新探针链接原动态库，没有修改原模型或运行时。12 份相关源码/头文件与原始源码归档逐字节核对一致。输出是经过 `en-US` 提示融合和 `joint.enc` 投影的 640 维向量，不能称为原始 1024 维编码器输出；没有向分类特征输入转录或预测器 token。

固定右上下文 0、每 20ms 投喂、每个编码器帧对应 80ms。沿用上游流式特征、缓存、起始补零和启动节奏，不在结束处补未来声音。官方 runner 的诊断接口只保留最近一块，首次 `step()` 产生两块时取不到第一块；这不表示原 ASR 丢弃了第一块。研究入口调用同一个编码器接口，逐块保存全部向量和其时间坐标。

训练会话 ES2003a 的十秒对照中，可观察到的 123 个原生参考向量与新入口逐值完全一致。五秒截断前缀与十秒回放的前 62 帧完全一致；将五秒后的波形取反，前 62 帧仍完全一致，后续向量发生变化。三分钟回放共 2,249 帧，其前十秒也精确复现；这验证了这些样本上的提取一致性与前缀行为，不是分类效果或全部输入的因果性证明。原生资源摘要均保持不变。

完整 ES2006a 开发回放生成 16,054 个投影。采用整个探针步骤返回时刻作为调用者可用时间，中位/P95/P99 相对当前 80ms 区间末尾约为 38.02/42.51/45.79ms，最大约 450.76ms，保留了启动积压。这不包含后续分类头、IPC、Hearlo 重采样前端、设备和物理输出；区间开头的声音可能已播放，只能对未播放部分应用增益。记录为模拟采集时钟加实测串行计算，不是完整实时产品延迟。

在训练分类器之前，固定 v5 标签和六个时序设置做理想判断：细粒度方案使用块内八个已知 10ms 动作标签；粗粒度方案仅在整块八帧都可弱化时处理整块。两者都在真实投影到达后才能提交，经过原 C++ 核心、100ms 缓冲、连续三帧确认、-18dB、5ms 攻击/10ms 释放和 5ms 回调。

| 分类头/IPC 假设额外耗时 | 理想 10ms 子帧判断 | 理想 80ms 整块判断 |
|---|---:|---:|
| 0ms | 73/85（85.9%） | 65/85（76.5%） |
| 5ms | 69/85（81.2%） | 41/85（48.2%） |
| 10ms | 34/85（40.0%） | 3/85（3.5%） |

六组正常/不确定保护掩码上的衰减均为零，这是使用已知标签主动保护的结果，不是模型安全性成绩。最初记录的是编码器内部就绪时间；复核改为更晚的完整步骤返回时间后，六组增益逐样本不变，旧记录保留。最终口径为 `step-completion-gate/report.json`。这些是固定坐标、标签与增益策略下的理想可行性检查，不是所有架构的数学上界，不证明 640 维特征能恢复块内边界，也不替代人工标签。现有模型最高实际覆盖及 S1 状态不因此变化。

由此启动 `build/research/nemotron-stream-head-v1/`：八场既有训练录音使用冻结原生编码器逐流提取，开发录音复用上述结果，不读试验会话或中文复核表。计划在训练前固定线性头与 `640 → 128 ReLU → 16` 两组，16 个 logits 对应八个连续 10ms 的保留/填充二分类；训练归一化只使用训练集。两组使用相同自然分布样本顺序、20 轮固定预算，并对全部检查点按预留 5ms 的事件覆盖和正常词保护联合选择。5ms 是待实测的预算，不是已经测得的分类头/IPC 延迟。

`native_stream_head.py` 已实现两类头及子帧标签/时间网格适配。`train_native_stream_head.py` 要求八场提取完整、计划/来源摘要一致，再进行训练集归一化、相同样本顺序的固定 20 轮训练及全部检查点评分。各检查点保留权重、概率、增益摘要、事件结果和实际编码器步骤返回时间；训练和开发说话人不得重合。每个 80ms 向量一次产生八个 10ms 判断，不表示每 10ms 就能提前发出结果。

六项定向测试通过，覆盖保护/忽略标签位置、子帧顺序、统一可用时间、未产出尾段、训练集归一化、全忽略批次损失、学习率预算与迟到结果拒绝。CPU 预检使用一场已完成的训练特征生成一次性归一化统计，不作优化：两种头梯度有限，保存/加载后的概率完全一致；新评分入口在完整开发录音上精确复现理想标签的 69/85 及增益逐样本摘要。另用 NumPy 独立实现两类头，完整 16,054 个开发向量与 PyTorch CPU 最大概率差分别为 `1.19e-7`、`1.79e-7`。这些未训练检查不代表分类能力或 MPS 耗时。

训练前已固定 `verification-plan.json`、18 项代码/预检来源摘要及代码快照。验证器已独立核对训练目标、归一化和样本顺序，以 NumPy 重算全部 42 个检查点，并精确复现 336 组原生增益及全部事件评分；两组的联合选择均为空。验证器不声称独立重跑优化器，也不把预留的 5ms 当成已测分类头/IPC 耗时。原始预检、完整结果及复现入口保存在 `build/research/nemotron-stream-head-v1/`。

分类头耗时对照另固定 `head-runtime-plan.json` 和 `benchmark_heads.py`：使用两组第 20 轮权重、开发向量的 256 个均匀采样位置，按 80ms 节奏分别运行 NumPy CPU、PyTorch CPU 和 MPS。计时包含输入复制、归一化、分类、softmax、主机/设备搬运及同步，另报调度等待和首次调用；不包含编码器、IPC、增益提交、模型加载或物理音频。两组训练、完整复核及其工作进程结束后才执行，六组对照已完成，抽样分类完全一致，后端间最大概率差约 `2.68e-7`。

| 第 20 轮分类头，计算 P95 | NumPy CPU | PyTorch CPU | MPS |
|---|---:|---:|---:|
| 线性 | 0.312ms | 1.179ms | 5.747ms |
| MLP128 | 0.455ms | 1.407ms | 5.443ms |

这次普通 Python 定时循环的调度等待 P95 约 5.05–5.17ms；NumPy 两组从计划调度时刻到返回的 P95 为 5.48/5.70ms，MPS 为 10.24/9.62ms。MPS 首次调用还分别花费约 358/171ms（不含模型加载），与预热后耗时分开记录。结果支持在后续候选中优先评估 CPU 小分类头，但不证明完整 5ms 预算或原生集成已通过；不能将这个独立定时循环的调度等待直接加到另一轮编码器时间上充当整机 P95。每组仅约 20 秒，外部系统负载未控制，不作为会议负载、功耗或长期后端排名结论。原始逐调用数据与报告在 `head-runtime/`，没有改变质量选择规则。

八场特征提取已正常退出，保存 131,187 个原生 80ms 投影及逐帧可用时间。最终缓存清单、计划摘要和冻结训练来源核对通过；两组各 20 轮训练及独立复核均正常退出。每组使用 127,219 个有标签投影，共 1,260 次更新，保留/填充目标数为 957,572/60,095。线性头最高有效覆盖为 0/85；MLP 在第 4 轮、阈值 0.5 时最高为 2/85（2.4%），该点正常词区间代理为 275.50/小时、累计衰减 3.534 秒。两组所有满足 ≤1/小时代理约束的点均为零有效覆盖，没有选定模型或过滤阈值。该次固定设置不进入实机集成，不继续扩大同批阈值扫描；线性优化充分性、分类/正常语音保护及真实时限仍需分别解决。原权重约 742MB、研究进程约 1.2GB，仍超出初始资源预算。该路线仅研究英文默认填充音，不证明自定义词语或中文效果。

补充的训练先验诊断只读取既有标签：训练正例约 5.91%，按训练频率作常数预测的开发交叉熵为 0.19986；两组第 20 轮分别为 0.29022 和 0.09413。线性头仍未优于简单频率基线，固定 20 轮的负结果不能单独证明线性不可分或已经收敛。报告为 `class-prior-diagnostic.json`，没有改变训练、阈值或选择规则。

另固定两组第 20 轮和原八阈值，仅将概率到达时间人为提前到每个源 10ms 帧末，诊断等待带来的损失。MLP 在阈值 0.5 下，真实编码器时序加 5ms 预算的半时长/有效事件为 2/85、1/85；虚构即时可用时为 50/85、24/85，正常词区间代理仍为 215.24/小时。说明该最终检查点同时存在分类/保护缺口和明显的时序损失，仅消除等待也不能达标。两组目标帧原始召回约为 54.4%/55.9%。这不是实际低延迟结果，也不替换主评分；源码、固定诊断计划及全部 16 组回放在 `timing-diagnostic/` 及其同级文件中，现有开发集仍不是盲测集。

## 原生线性头的优化充分性对照

上一节固定 20 轮线性头的开发交叉熵为 0.29022，劣于按训练集正例频率预测的 0.19986。因此增加两次有界全批次实验，只检查优化不足能否解释该线性头的失败。两次均保持原生 640 维特征、v5 八场训练/一场开发、训练集归一化、10ms 子帧标签、原八阈值及实际编码器到达时间加预留 5ms；没有读取试验会话或中文材料，也没有改变保护掩码与 85 个事件分母。

`native_linear_convergence.py` 将原八组两类 logits 写成等价的八个线性 log-odds，共 5,128 个参数。使用 CPU Float64、两线程、全批次无权重交叉熵和 L-BFGS 强 Wolfe 搜索，不加正则。原 AdamW 使用过解耦权重衰减，因此这是优化充分性补充，不能称为仅改变优化器的单因素实验。最终导出对称 Float32 两类 logits，复用原推理和增益核心。

| 实验 | 实际迭代 / 目标函数求值 | 最终训练梯度最大绝对值 | 开发交叉熵 | 最高有效覆盖 | 联合合格点 |
|---|---:|---:|---:|---:|---:|
| `nemotron-linear-convergence-v1` | 200 / 208 | 1.739e-4，达到迭代上限 | 0.105285 | 1/85 | 0 |
| `nemotron-linear-convergence-v2` | 236 / 252 | 8.446e-6，达到 ≤1e-5 标准 | 0.105575 | 1/85 | 0 |

第一轮从旧第 20 轮权重开始，预算为 200 次迭代、400 次求值。第二轮精确恢复第一轮保存的双精度参数，核对起点的训练和开发损失，只重新建立优化器历史；预先固定最多再执行 5,000 次迭代、10,000 次求值，实际在 236 次迭代时达到训练梯度标准。停止条件不读取开发指标，每次只评估最终模型。达到该数值标准不保证泛化、全局目标误差或产品质量。

最终阈值 0.5 时，1/85 个事件满足半时长衰减及邻域保护，正常词衰减 3.094875 秒、区间代理 232.45/小时；阈值 0.98 及以上时正常词区间代理归零，覆盖也归零。开发损失较第一轮略升，未按开发结果回选模型。证据支持结束同一线性头的预算追加；该表征、目标和线性决策在本次时限下仍未通过，不把结论扩展为所有实时声学模型都不可行。

两次 `verify.py` 在独立进程中用 NumPy 重算完整训练目标和解析梯度，并核对归一化、保存参数、Float32 导出及完整开发概率。导出概率最大差分别为 3.00e-6、2.75e-6；各自八组原生增益摘要及全部评分逐项一致，联合选择从复算指标重建。没有独立重放全部优化器步骤。此前三项定向测试覆盖二分类参数等价、不平衡先验优化和导出子帧顺序，记录为第一轮的 `tests.json`。

固定计划、运行脚本、日志和独立核验分别保存在 `build/research/nemotron-linear-convergence-v1/`、`build/research/nemotron-linear-convergence-v2/`，权重与完整评分在对应的 `build/models/` 同名目录。运行命令为 `.venv/bin/python build/research/nemotron-linear-convergence-v2/run.py`，独立核验为同目录 `verify.py`；两个入口均拒绝覆盖已有结果，复现需使用新的固定计划和输出目录。原有实验和模型保留，当前候选未启用，完整分类头/IPC 与物理延迟仍未验收。

## 当前声学与已返回上下文融合

`build/research/causal-context-fusion-v1/` 检验另一种时间安排：每 10ms 用当前因果 log-Mel 特征判断，只将已经返回的 Nemotron 投影作为过去上下文，不等待当前 80ms 编码块。每个判断点选取完整编码步骤返回时间不晚于该点的最后一个投影；首次返回前，投影、年龄和可用标志均为零。九场录音的全部索引已用独立推进指针核对。开发录音的上下文源音频年龄中位数/P95 为 80/110ms，最大 390ms；起始 53 个 10ms 判断点尚无可用上下文。这是历史特征的年龄，不是新模型或整机延迟。

两组都从已有 `acoustic-en-expanded-v3-w256-gain18` 的 256 通道、63 帧因果 TCN 主干初始化，保留其训练集归一化，替换原五类输出。当前 256 维声学隐藏向量与已返回的 640 维标准化投影、源音频年龄及可用标志拼接，再经过 `898 → 128 ReLU → 2` 逐点分类头；共 1,110,146 个参数。对照组将全部 642 个上下文输入置零。两组初始权重和训练切片逐项相同，TCN 与分类头均可训练，原生编码器保持冻结。

沿用 v5 八场训练与 ES2006a 开发数据，保持保护掩码、忽略标签和事件分母，不读试验集或中文材料。种子 24，固定 20 轮×100 步、每批 16 段、每段 256 个目标帧及此前 62 帧声学历史；仅采样至少半数目标有标签的训练切片。使用无权重二分类交叉熵，AdamW 主干/分类头初始学习率为 `5e-5/5e-4`，余弦下降到十分之一，权重衰减 `1e-4`、梯度裁剪 1，不增加增强或开发早停。只评估第 0/5/10/15/20 轮的原八阈值，以原覆盖/正常词保护联合条件选择，不自动追加预算或阈值。

当前帧的前端、分类头和 IPC 暂按 5ms 预算渲染，100ms 缓冲、三帧确认、-18dB 和原攻击/释放策略不变。该预算及同时运行编码器和 TCN 的调度尚未实测，结果只能作为该假设下的质量对照；正式集成还需满足实际采集分块、IPC 和物理输出时限，不能据此宣称实时通过。

八项定向测试通过，覆盖结果到达时间、未来数据隔离、分块等价、保护标签、同序采样及切片坐标。真实初始批次的 CPU/MPS 概率最大差为 2.38e-7、分类一致；主干与分类头均有有限非零梯度。首次预检选择了全为未标注区域的前三秒前缀，被损失检查正确拒绝；现改为延伸到首个有标签帧之后，原计划、代码和错误日志保留在 `preflight-initial-failure/`。正式训练前固定更新后的计划、预检和独立核验脚本摘要。

两组各 20 轮训练与后续独立核验均正常退出。每组执行 2,000 次更新，保留五个检查点，两组共 80 个固定评分组合，没有联合合格点。执行入口为同目录 `run_training.py`，完成记录为 `run-progress.json`；入口拒绝覆盖已有运行。

| 第 5 轮、阈值 0.5（各组最高有效覆盖点） | 纯声学 | 融合已返回上下文 |
|---|---:|---:|
| 半时长衰减 ≥6dB | 25/85 | 34/85 |
| 邻域保护通过后的有效覆盖 | 14/85（16.5%） | 16/85（18.8%） |
| 正常词衰减区间代理/小时 | 169.32 | 218.11 |
| 正常词累计衰减 | 5.597125 秒 | 5.816250 秒 |
| 满足 ≤1/小时代理约束的最高有效覆盖（全部固定检查点） | 0/85 | 0/85 |

最终第 20 轮的开发交叉熵分别为 0.135127、0.104382；同一阈值 0.5 下有效覆盖为 11/85、14/85，正常词衰减均有 166.45 个区间/小时，累计时长分别为 5.532875、4.693000 秒。上下文改善了部分检出和损失，但没有解决正常语音保护，半时长检出本身也远低于 70%。两组都未选定模型或阈值，不自动追加训练或扩大同批扫描。

独立核验重新检查九场时间索引及动作标签、相同训练切片和初始权重，并在每个检查点上核对三个真实 CPU 窗口。两组最终检查点的完整开发预测与 MPS 保存结果最大差为 7.75e-7、6.56e-7；分类和全部八阈值判断均无变化。未来声学及上下文扰动没有改变过去预测。全部 80 组原生增益摘要及逐项评分精确复现，联合选择从结果重建；没有独立重放优化器步骤。记录为 `verification.json`。这些证据不验证 5ms 假设或真实双线程调度，候选未进入实机，S1 保持未通过。

## AMI 应答行为附加监督

2026-10-21另接入原包的逐词`disfluency`层，见[提取与对照](../../build/research/ami-disfluency-reuse-v1/RESULTS.md)。`disfluency_supervision.py`只导出发布者用法证据，不写训练掩码或人工表；52份源XML提取3,338条词记录，训练2,256个默认目标已有明确hesit依据。其语义来源可复用，但词时间仍是自动对齐；这些目标原已存在，保护冲突也已被旧规则排除，不能以此重跑同配置并声称增加了修正监督。

AMI 已公开的 [对话行为标注](https://groups.inf.ed.ac.uk/ami/corpus/annotation.shtml) 和 [标注手册](https://groups.inf.ed.ac.uk/ami/corpus/Guidelines/dialogue_acts_manual_1.0.pdf) 区分 `bck`（听者应答）与 `stl`（维持话轮的停顿），可补充仅按 `um/uh` 拼写生成标签所缺的用法信息。手册同时允许一些填充音留在其他行为区间内，因此不能将所有非 `stl` 当作正常词，或将完整 `stl` 片段当作填充音边界。对话行为可使用上下文、声音与视频线索，不证明仅凭当前声学帧就能正确分类。

`dialogue_supervision.py` 从已有 `ami_public_manual_1.6.2.zip` 提取附加标注；归档内 `LICENCE.txt` 明确为 CC BY 4.0。没有下载新音频、使用教师预测或修改原数据。输出 `.cache/ami-dialogue-supervision-v1/` 包含逐词行为映射、10ms 掩码、来源摘要和许可；它是现有 v5 的独立附加数据，不替换训练目标或评估真值。

NITE 引用按 XML 文档顺序解析并包含两端，拒绝跨文件、未解析或倒置区间及重复词归属。掩码只覆盖有时间的词本身，不填满两个词之间的静音。可用应答帧要求原标签为正常、存在正常词保护、没有不确定声音、仅一位说话人活动、没有其他行为词重叠；缺少时间、截断词和非词语占位符均不提升为有效监督。`um/uh/er/erm` 的行为冲突单独记录，不自动修改任何正例或事件分母。

| 原划分 | 应答词 | 有可用帧的应答词 | 可用帧时长 | 应答掩码内原填充音正例帧 |
|---|---:|---:|---:|---:|
| 八场训练，32 人 | 425 | 104 | 36.74 秒 | 23 个 10ms 帧 |
| ES2006a 开发，4 人 | 47 | 12 | 6.30 秒 | 65 个 10ms 帧 |

训练的应答词中有 12 个、开发中有 1 个按拼写属于目标词；大部分训练冲突已被原重叠规则排除，实际仍为填充音正例的只有表中帧数。这说明存在需要核对的语义分歧，不足以据此重写全部目标标签。训练 37 个词没有行为类型；开发的一个行为节点缺少类型指针，涉及 7 个非标点词，均保留未知，不猜测类别。首次导入在该节点停止，原计划、日志、源码及八场训练副本保留；明确未知类型规则后才重新完成导入。

```sh
.venv/bin/python -m unittest discover -s Tools/AcousticBaseline -p 'test_dialogue_supervision.py' -v
.venv/bin/python Tools/AcousticBaseline/dialogue_supervision.py \
  --plan build/research/ami-dialogue-supervision-v1/plan.json \
  --output .cache/ami-dialogue-supervision-v1
.venv/bin/python build/research/ami-dialogue-supervision-v1/verify.py
```

输出目录已存在时导入器拒绝覆盖，复现请另选目录。7 项测试通过；独立核验逐一从原 XML 重建九场词归属及五类掩码，全部相等，八场训练结果也与首次导入保存的数组一致。原 v5 数组、85 个开发长事件、模型及中文复核表未变，没有读取试验会话或训练模型。冻结计划、官方文档快照、失败/成功记录和核验保存于 `build/research/ami-dialogue-supervision-v1/`。

这层监督提供新的用法信息，但有效独立应答样本较少，时间边界仍为未复核的强制对齐结果。后续实验见“应答监督匹配对照”一节；不能把导入成功当作质量或时延改善。中文、人工边界和最终盲测缺口继续保留。

## 人工复核材料

`export-review.py` 默认生成 `build/review/acoustic-en-pilot/`，包含 24 组原声/处理声 WAV、`review.csv`、来源摘要与 AMI 原始许可。片段选择包括长填充音暂定标签和正常词语衰减候选，属于错误分析样本，不代表总体分布。

先根据原声确认填充用法、声学边界和重叠，再对比处理声判断正常内容是否受损。复核表的时间使用原始整场坐标，片段局部时间加 `clip_start` 即可换算。空白字段始终表示尚未复核，不能自动视为通过。导出工具遇到已有目录时会停止，以保护人工修改；需要重新导出时指定新的 `--output`。


## 应答监督匹配对照

`classla-response-supervision-v1` 固定既有 CLASSLA 非因果 1024 维特征，比较原二分类头、把保留原声拆成普通/应答两类的三分类头，以及数量相同的随机类别对照。二分类头为 2,050 参数，两个三分类头为 3,075 参数；三分类头复制原正常权重并按训练先验拆分偏置，初始合并概率最大差为 `1.79e-7`，全部初始原生增益评分相同。随机对照只用于研究。

使用 v5 八场训练和一场开发，原标签、事件、正常/不确定掩码及 85 个长事件分母不变。三组训练一致排除触碰应答/填充音冲突的 11 个原有效 20ms 对。保留 507,751 个训练帧，其中保留原声 478,248 帧、填充音 29,503 帧；应答子类要求两个 10ms 帧均符合保守掩码，共 1,792 帧、35.84 秒，占保留原声帧的 0.375%。随机类别在各训练会话的正常、确定、无重叠词帧中等数量抽取；开发标签不参与先验和抽样。

三组使用相同 seed24 训练抽样、CPU float32 两线程，各 20×100 步、每批 4,096 帧，无类别权重或额外归一化。AdamW 学习率固定 `1e-4`、权重衰减 `0.01`、梯度裁剪 1；不追加轮数、早停或扩大概率网格。评估第 0/5/10/15/20 轮与原八阈值，沿用 D=100ms、三帧确认、-18dB 原生增益；评分仍假设离线特征即时可用，实际未来音频依赖另外保留。

| 训练组 | 第 20 轮合并二分类开发损失 | 训练后最高有效覆盖 | 该点正常词区间代理/小时 | 该点正常词衰减秒数 |
|---|---:|---:|---:|---:|
| 原二分类 | 0.079850 | 45/85，52.9% | 63.14 | 4.03475 |
| 真实应答类别 | 0.079912 | 45/85，52.9% | 63.14 | 4.03475 |
| 随机类别对照 | 0.079861 | 45/85，52.9% | 63.14 | 4.03475 |

表中三组最高覆盖点均为第 15 轮、阈值 0.8，半时长衰减为 56/85；不是部署选择。每组 40 个组合均无覆盖/保护联合合格点，满足正常词区间代理 ≤1/小时的候选均为零有效覆盖。区间代理不等于人工判定的明显误伤次数。包含第 0 轮原头时最高仍为 47/85。真实应答组在部分匹配点有小幅得失，但所有匹配点的 6.30 秒可用开发应答子集衰减时长都与两个对照相同；表中点为 0.217125 秒。因此本次稀疏辅助监督没有显示应答保护收益，也没有证明其他监督方法无效。

5 项目标构造/初始化/梯度测试通过；优化前独立重建九场词掩码、八场目标及随机类别，并核验初始增益相同。优化后核对训练抽样一致，以 NumPy float64 重建全部 15 个检查点概率，最大差 `3.67e-07`，分类和八阈值判断均无翻转；120 组保存增益及全部评分精确重放，独立概率生成的评分也相同。未声称重放全部优化轨迹。作者分类头及本轮特征/标签缓存、增益库、安装驱动、安装包及中文待审表保持原摘要。

复现入口：

```sh
.venv/bin/python Tools/AcousticBaseline/train_response_head.py \
  --plan build/research/classla-response-supervision-v1/plan.json \
  --sources build/research/classla-response-supervision-v1/execution-sources.json --preflight
.venv/bin/python build/research/classla-response-supervision-v1/run_training.py
.venv/bin/python build/research/classla-response-supervision-v1/verify_response.py
.venv/bin/python build/research/classla-response-supervision-v1/compare_results.py
```

输出目录存在时训练拒绝覆盖，重新实验需要单独计划和目录；已有结果可直接运行核验。计划、前置检查、来源快照、日志和汇总位于 `build/research/classla-response-supervision-v1/`，三组模型位于 `build/models/classla-response-supervision-v1/`。未来音频依赖仍为中位 3,005ms、最大 5,005ms，不能进入实时 100ms 播放链路；没有新增整机延迟、中文、人工边界或盲测资格。模型保持禁用，S1 未通过。


## 训练会话扩充

`ami-training-expansion-v1` 在读取候选转录前固定选择原八组训练说话人的全部其余 24 场会话，不依据模型错误或应答数量筛选。官方全局说话人 ID 验证新增录音仍来自原 32 位训练说话人，与开发、试验的 8 位说话人不交叉；它增加会话和任务阶段覆盖，没有增加说话人多样性。音频和转录许可见 [AMI 官方说明](https://groups.inf.ed.ac.uk/ami/corpus/)，附加标注的 CC BY 4.0 许可、署名和来源快照随实验保存。

先从官方 HTTPS 下载每场最多 64KiB 的 WAV 文件头，按实际 PCM 帧数运行未经修改的 v5 标签构造和应答掩码规则。24 场均通过结构检查；10 个倒置非词语区间、4 个非词语占位区间及 2 个截断目标继续按原政策隔离，没有修造声学边界。随后下载完整音频，共 1,660,575,926 字节，逐个验证长度、16kHz 单声道 PCM16 格式、文件头一致性并记录 SHA-256；摘要来自本地完整下载，不冒充发布者提供的校验和。下载上限 3GiB，保留至少 8GiB 空间，本轮没有建立大型编码器特征缓存。

| 训练材料 | 会话数 | 录音时长 | 有可用帧的应答词 | 应答可用帧时长 |
|---|---:|---:|---:|---:|
| 原训练集 | 8 | 2.92 小时 | 104 | 36.74 秒 |
| 新增 | 24 | 14.41 小时 | 512 | 166.98 秒 |
| 合计 | 32 | 17.33 小时 | 616 | 203.72 秒 |

表中应答时间使用 10ms 网格，尚未施加分类头的 20ms 成对筛选。新增可用词包含 106 个 `mm`、94 个 `mm-hmm`、169 个 `yeah`；新增 5,189 个按拼写取得的暂定填充音事件不是已复核真值。新增材料只有 1 个 `er` 字面事件，经原保守规则处理后 `er/erm` 有效正例仍为零；没有补齐中文。

输出数据为 `.cache/acoustic-training-expansion-v1/dataset.json`，应答附加数据为 `.cache/ami-training-expansion-v1/sidecars/dataset.json`。原九场训练/开发 NPZ 及其附加数据继续引用原文件，完整原事件和保护范围逐项不变；新 24 场另存原声、因果 log-Mel、标签与掩码。每条会话的 `audio_file` 指明实际位置，后续实验应读取该字段，不能假定所有音频都在旧目录。原数据、旧模型和旧训练计划仍保留原绑定。

独立验证从原 XML 重建新增 24 场的完整动作标签、正常/不确定掩码、事件、对话词归属与五类应答掩码，全部相同；核验全部音频摘要及 72 个首/中/末特征帧，最大特征差 `0`。原开发文件、事件分母、说话人隔离、增益库、驱动、安装包及中文待审表摘要不变。研究代码编译检查通过，本轮未改变标签算法或产品运行时代码。

执行入口（已有输出不能覆盖，新实验需使用独立目录和计划；已有结果可直接运行核验）：

```sh
.venv/bin/python build/research/ami-training-expansion-v1/audit.py
.venv/bin/python build/research/ami-training-expansion-v1/import_training.py
.venv/bin/python build/research/ami-training-expansion-v1/verify.py
```

计划、下载摘要、错误隔离记录、覆盖诊断和独立核验位于 `build/research/ami-training-expansion-v1/`。该导入阶段未进行模型训练，其材料随后用于下一节的固定预算对照；数据增加本身不构成效果、实时延迟、人工听感或盲测结论，原 S1 门槛保持。


## 数据规模与有限未来上下文对照

`acoustic-data-lookahead-v1` 固定 2×2 方案：原 8 场/扩充 32 场训练，以及 0/40ms 未来音频。四组复用同一份声学模型初始权重和原训练集归一化，1,110,146 个参数；沿用现有声学/上下文融合类，但上下文输入全部为零，不运行 Nemotron。保持该结构只是匹配已有对照，不代表部署需要保留无效输入列。

每组 MPS float32 训练 20 轮，每轮 100 次更新、批量 16、目标片段 256 个 10ms 帧，种子 24。AdamW 的声学主干/分类头初始学习率为 5e-5/5e-4，余弦降至十分之一。按会话均匀抽样，再从至少一半目标有效的片段均匀抽样；同数据组的 0/40ms 实验共用完全相同的保存片段。不同数据组保持更新和目标槽位数相同，但使用不同录音，扩充集每段录音的重复次数更少；这是计算预算对照，不是收敛证明。

标签采用现有 v5 安全动作，四组共同忽略训练中的应答/填充音冲突帧，没有新辅助类别、重加权或数据增强。原开发事件、正常/不确定保护及 85 个长事件分母不变。新增数据仍来自原 32 位说话人。均匀会话抽样下，原/扩充组实际重复抽到的应答帧时长为 328.38/272.90 秒，不能把独立应答材料增加解释为训练时应答曝光量增加。

对源帧 i，40ms 组使用 i+4 帧的声学输出。相同 63 帧感受野整体后移：用 40ms 未来替换最旧的 40ms 历史，并未保留全部原历史再扩展窗口。特征自身是 20ms 尾随窗。预测可用时间为源帧结束加 0/40ms，再加假设的前端/分类头/IPC 5ms；增益仍使用原 C++ 核心的 100ms 播放缓冲、-18dB 和三帧确认。40ms 消耗已有缓冲内的决策余量，没有另增播放缓冲。末尾缺少真实未来的四帧保持原声，不用零填充未来输出。

只在预定第 0/5/10/15/20 轮和原八个阈值评估：

| 数据与未来上下文 | 训练后最高有效覆盖 | 轮数/阈值 | 该点正常词区间代理/小时 | 第 20 轮开发损失 |
|---|---:|---:|---:|---:|
| 原 8 场，0ms | 18/85，21.2% | 5/0.5 | 160.71 | 0.130425 |
| 原 8 场，40ms | 21/85，24.7% | 20/0.5 | 149.23 | 0.127878 |
| 扩充 32 场，0ms | 16/85，18.8% | 15/0.5 | 241.06 | 0.115394 |
| 扩充 32 场，40ms | 24/85，28.2% | 20/0.5 | 186.54 | 0.110574 |

表中为各组训练后最高覆盖诊断点，不是部署配置。包含第 0 轮的全部 160 个组合均无联合合格点；限制正常词衰减区间代理 ≤1/小时后，四组最高有效覆盖均为零。区间代理不是人工判定的明显误伤次数。各组变化与匹配点差异完整保存在汇总报告，不能仅用较低开发损失宣布效果改善。没有追加训练预算、阈值或试验集评分。

同数据组的 32 个训练后匹配点中，40ms 组在原/扩充数据上分别有 11/13 个点提高有效覆盖、1/0 个点降低覆盖；正常词区间数仍有增有减。新增数据的匹配点也有得失。因此有限未来在本次设置中改善了部分折中，但没有解决联合门槛。表中四个最高覆盖点的 6.30 秒可用应答子集衰减均为零，本次没有证明新增应答材料改善了该子集保护。

5 项新单元测试通过；训练前核对真实权重的 CPU/MPS 概率、梯度、分块/前缀及原 R0 初始增益。训练后独立重建目标和片段抽样，20 个保存检查点共 60 个 CPU 窗口与 160 组保存增益通过核验；四组最终整场 CPU 推理最大概率差 8.05e-07，分类和八阈值判断均无翻转，32 组 CPU 增益评分完全一致。四组最终模型超出声明未来范围的扰动均不改变既有输出。未重放完整优化轨迹。

```sh
.venv/bin/python -m unittest discover -s Tools/AcousticBaseline -p test_bounded_acoustic.py
.venv/bin/python build/research/acoustic-data-lookahead-v1/preflight.py
.venv/bin/python build/research/acoustic-data-lookahead-v1/run.py
.venv/bin/python build/research/acoustic-data-lookahead-v1/verify.py
.venv/bin/python build/research/acoustic-data-lookahead-v1/compare_results.py
```

训练和汇总拒绝覆盖已有输出；重复实验须另设计划和目录，现有结果可直接运行核验。研究计划、来源快照、抽样、日志及汇总位于 `build/research/acoustic-data-lookahead-v1/`，模型在 `build/models/acoustic-data-lookahead-v1/`。原增益库、驱动、安装包及中文待审表摘要不变。开发集重复使用、弱边界、中文、`er/erm`、自定义词语与人工质量缺口仍在；5ms 处理和真实整机延迟没有新增测量。模型保持禁用，S1 未通过。


## 固定预测的时序与判断诊断

`acoustic-decision-timing-v1` 只读取上一节四组模型的第 20 轮保存概率，以及原八个阈值。32 个原定时序点逐一与“概率在源 10ms 帧结束时立即可用”的反事实比较：保留概率、末尾无未来时的旁路、100ms 播放缓冲、三帧确认、-18dB 与原事件/保护掩码。反事实人为去掉 0/40ms 未来等待和假设的 5ms 处理，预测本身仍使用原未来信息，因此不是可实现的在线模型。

32 对增益逐样本完全相同，全部事件及正常词评分一致：

| 最终第 20 轮，阈值 0.5 | 原定时序有效覆盖 | 假设即时可用 | 安全目标帧召回 |
|---|---:|---:|---:|
| 原 8 场，0ms | 12/85 | 12/85 | 32.0% |
| 原 8 场，40ms | 21/85 | 21/85 | 34.7% |
| 扩充 32 场，0ms | 14/85 | 14/85 | 38.7% |
| 扩充 32 场，40ms | 24/85 | 24/85 | 41.3% |

本表固定最终轮数，与上一节跨预定检查点取得的最高覆盖不同。帧召回基于全部有效弱动作标签，不能当作长事件覆盖率或人工质量。扩充数据/40ms 最终模型中，85 个长事件有 46 个衰减不足半时长、15 个达到半时长但损伤邻近正常/不确定声音、24 个通过。决策区间中存在被播放游标裁短的提交，但先前提交已安排了增益，所以裁短计数本身不表示新增听感损失。

另用现有安全动作标签直接构造理想判断，分别按 0/40ms 未来加 5ms 处理到达，两组均为 75/85（88.2%），正常/不确定掩码上的衰减均为零。剩余 10 个事件在现有安全标签中的覆盖本来就不足一半，其中 3 个处于开头已隔离区域；其他涉及正常词或不确定掩码。分母仍为 85，没有删除、重标或改动保护范围。该参照使用已知标签，不是训练模型、可靠声学真值或数学最优上界。

这些结果将本轮固定预测的缺口定位到判断与保护：在既定 5ms 假设下，单纯提前同样的判断没有收益。它不否定更好的声学表征、监督或上下文能够改变预测，也不说明真实集成处理一定能在 5ms 内完成；原整机延迟、中文、盲听和盲测门槛保持。

执行前固定计划与来源摘要。7 个合成包络案例覆盖按时、过期、部分裁短、过早提交、重叠、回调边界和永不到达，另核验八阈值的独立连续区间/三帧确认实现。完整 66 组包含 32 原定时序、32 反事实、2 标签参照：原 32 组增益摘要和评分精确复现；全部增益与直接按源样本坐标计算的独立包络最大差 5.96e-08，≥6dB 掩码及评分完全相同。随后独立重建 32 份帧混淆矩阵、核对所有保存评分及事件分解，来源和受保护工件摘要不变。

```sh
.venv/bin/python build/research/acoustic-decision-timing-v1/diagnose.py
.venv/bin/python build/research/acoustic-decision-timing-v1/verify_report.py
```

诊断拒绝覆盖已有输出；原结果可直接运行报告核验。计划、源快照、66 份评分、事件诊断和汇总位于 `build/research/acoustic-decision-timing-v1/`。没有新增训练、阈值、试验集评分或音频设备实验，没有改变原候选选择或启用模型。该次只读设备检查仍为 HAL `not_loaded`，本机输出仍仅内置扬声器和显示器；这些外部验证条件未变化。

## 原生工程的层状态缓存

当前工程构建复用原 width-256 TCN 权重，通过显式层状态避免每 10ms 重算整段 63 帧历史。它仍是未通过质量验收的英文实验模型，默认不开启处理；归一化、前端、63 帧决策预热、阈值和增益规则保持原值。

已有原模型目录准备好后，生成独立运行资源（输出目录必须尚不存在）：

```sh
.venv/bin/python Tools/AcousticBaseline/export-stateful.py \
  --source build/models/acoustic-en-expanded-v3-w256-gain18 \
  --output build/models/acoustic-en-expanded-v3-w256-gain18-stateful
```

导出不会训练或下载，检查图结构并保留原训练/质量元数据，另记录原权重、参考图和转换代码摘要。导出成功不代表完成数值或质量验收。原生引擎支持原窗口图作为显式对照，以及 `features/history → probabilities/next_history` 的缓存图；未知形状直接失败，没有推理失败后的模型替换。缓存为 `[1,256,62]` 的 Float32，流重置时清零，配置更新仅撤销决策历史。完整既有会话的原生概率/八个阈值/动作，以及分块和重置对照见 `build/research/detector-stateful-v1/`。

工程应用默认使用单帧矩阵图，仍使用同一 FP32 权重和历史接口。用显式选项准备该目录（普通导出仍保留上面的卷积对照）：

```sh
.venv/bin/python Tools/AcousticBaseline/export-stateful.py \
  --source build/models/acoustic-en-expanded-v3-w256-gain18 \
  --output build/models/acoustic-en-expanded-v3-w256-gain18-gemm \
  --single-frame-gemm
```

2026-10-19 [数值及原生对照](../../build/research/detector-gemm-v1/RESULTS.md)通过完整既有 21 分钟录音、八阈值动作及重置/分块检查；实时节奏引擎 CPU 减少约 44%。[四轮真实 XPC 对照](../../build/research/detector-gemm-xpc-v1/RESULTS.md)的检测服务 CPU 减少约 38%，12,000 次请求全成功、处理区间一致。显式选项导出的图与已测候选逐字节相同；随后候选完整路径约8分钟测得CPU单核17.14%、RSS峰值218.75MiB，独立暂停/恢复完成，见[实际资源](../../build/research/gemm-product-runtime-v1/RESULTS.md)。`Tools/build-app.sh` 已选择上述矩阵图目录；这是计算开销改进，不是模型质量、全部设备资源预算或物理延迟验收。
