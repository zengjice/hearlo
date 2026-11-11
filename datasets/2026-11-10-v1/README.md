# 2026-11-10 数据快照

本目录保存 Build15/16 当前主线所依赖的核心数据、原始复核证据和历史资源索引。训练、产品模型及原文件没有因归档改变。

| 文件或目录 | 内容 |
|---|---|
| `catalog.json` | 总目录与计数 |
| `manifests/chinese-reviewed.json` | 327条主审记录、307个源作业、源坐标及动作/用途标签 |
| `manifests/qwen-legacy-train.json` | 281个旧训练上下文的精确输入与格级标签 |
| `manifests/qwen-exposed-dev.json` | 50个已曝光开发回归上下文 |
| `manifests/meeting-ec32e540.json` | 97.3秒新会议、用户37个区间、完整源级监督、20ms标签与原采样包 |
| `manifests/historical-datasets.json` | 早期AMI等实验的数据版本索引；版本有重叠 |
| `audio/` | 原始/复核音频和部分历史听感对照音频；真正参与训练以清单为准 |
| `inputs/` | 训练和回归实际使用的16kHz分析输入，包含历史量化PCM文件 |
| `labels/` | 固定格级监督及源位置所有权；保留原格式 |
| `recordings/` | 原始真实会议诊断ZIP，含原声、处理声、增益及事件 |
| `evidence/` | 原始JSON/CSV反馈、复核包、来源说明和历史处理记录 |
| `asset-index.json` / `evidence-index.json` | 文件SHA256、大小及原位置 |
| `manifest-sha256.json` | 数据清单和索引的摘要，防止标签或划分被静默改写 |
| `external-resources.json` | 未复制的完整公开长录音和可重建特征位置 |
| `verification.json` | 快照内部独立校验结果 |

`manifests/`中的音频/输入/标签引用均相对**本目录**，不是相对`manifests/`。原始`evidence/`保留历史绝对路径和当时状态，不能把其中旧的“尚未训练”标记解释成当前状态；例如真实会议当前已训练，以上清单明确标为`adaptation_train_only`。

动作标签与音类标签分开：`default_action`、`source_action_spans`、格级`action`使用1弱化、0保留、−100忽略。`safe_action`保留原用途判断，`source_pool_spans`是另一套音类任务，包含2等类别，不能当作二分类动作。没有修改“嗯”的原人工用途，也没有把未知改成负例。

新会议16弱化、6保留、15未知；排除边界不确定带后，监督时长为6.480秒弱化、86.482秒保留、4.338秒忽略。保留包含已完整复核的背景和停顿，不全是正常词。20ms格为324正、4322保留、219忽略。整份会议已入训练，不能将相邻片段分别当训练和独立测试。

核心数据有独立实文件；移动此目录不影响核心校验。完整原始公共录音、模型权重和大型编码缓存没有打包。归档历史证据不等于为所有旧样本授予可训练或独立评测资格。
