# Hearlo v0.2 S3：配置与分发

2026-11-26 Build38 已交付。异机 Build37 诊断显示恢复进程在首个音源观测之前因心跳超时退出。原生回归注入 1.5 秒 Core Audio 查询，在旧代码复现退出码 75。等待恢复时，音源查询在独立队列运行。等待进程持续收发心跳，可接受暂停和停止，只有有效的播放观测才能触发接入。查询较慢时界面显示「正在确认应用播放状态」；诊断记录查询已等待时长和超时所处阶段。53 项 CTest、Developer ID 签名及只读 DMG 核验通过，模型与图标和 Build37 的摘要一致。飞书配 AirPods 的退会和重新播放待实机复测。包 `dist/Hearlo-0.2.0-Dual-Model-GPU-Trial-b38-Gravtice.dmg`，SHA256 `d738724a45bfb0af27bd0f6bd94ec38735e3246e1ce20b47134a6dc69b213bc0`。核验见 [Build38 记录](../../build/reports/standby-heartbeat-build38/verification.json)。

2026-11-25 Build37 已交付。异机 Build36 诊断确认已重试一次，新路由准备完成后在 AudioDeviceStart 阶段超时，回调仍是零帧。恢复进程先观察选中的应用，界面显示「等待应用播放」。确认恢复播放后才启动音频设备，等待期间可以手动停止，播放中的回调时限保持 500 毫秒。本机原生探针确认等待时不打开音频设备、可正常停止，并能在测试应用开始静音播放后发起接入。受控测试覆盖两轮恢复、等待中停止、监测中断和播放中回调中断。52 项 CTest、Developer ID 签名及只读 DMG 核验通过，模型与图标和 Build36 的摘要一致。飞书配 AirPods 的会议结束场景待实机复测。包 `dist/Hearlo-0.2.0-Dual-Model-GPU-Trial-b37-Gravtice.dmg`，SHA256 `e7227498fce9de09ed2d8d469cff9ba1b1cea5cfd69908282cc461db038a45f6`。核验见 [Build37 记录](../../build/reports/deferred-idle-recovery-build37/verification.json)。

2026-11-25 Build36 已交付。异机 Build35 诊断确认飞书的 3 个音频进程均已停播，随后后台超过 500 毫秒没有新进度报告，接入因此断开。Build36 在同一轮已确认停播后自动重建接入一次。确认音频恢复后，下次停播可以再次恢复。受控测试覆盖连续两轮停播与恢复、持续不上报，以及播放中失去回调。诊断新增 `idle_recovery_attempts`。52 项 CTest、Developer ID 签名及只读 DMG 核验通过，模型与图标和 Build35 的摘要一致。飞书配 AirPods 的会议结束场景待实机复测。包 `dist/Hearlo-0.2.0-Dual-Model-GPU-Trial-b36-Gravtice.dmg`，SHA256 `7b0b17a569c2a3d29f8f03a70efcd4d975133e031d0706bd0b6e7345a1ec21c8`。核验见 [Build36 记录](../../build/reports/idle-recovery-build36/verification.json)。

2026-11-25 Build35 已交付。Core Audio 已确认停播时，暂未复核身份的进程不再触发回调超时误报。接入保持等待，应用再次播放时自动恢复处理。诊断导出增加待复核进程及其中正在输出的数量。52 项 CTest、Developer ID 签名和只读 DMG 核验通过，包内模型与 Build34 的摘要一致。飞书配 AirPods 的会议结束场景待实机复测。包 `dist/Hearlo-0.2.0-Dual-Model-GPU-Trial-b35-Gravtice.dmg`，SHA256 `64d540262d7ce92890577cc53cf5f8bf100fe94081cd080127dfbf28ef8785f5`。核验见 [Build35 记录](../../build/reports/idle-output-build35/verification.json)。

2026-11-18 Build34已交付。主窗口和菜单栏面板在「工程试用」旁显示 `0.2.0 · Build 34`，版本和构建号取自应用包。Mac构建、打包脚本检查、签名、只读DMG和版本元数据核验通过。包 `dist/Hearlo-0.2.0-Dual-Model-GPU-Trial-b34-Gravtice.dmg`，SHA256 `6dcecfef388a925af74510e8c1d84face02c6203de61106e6a246b7146d95ce6`，核验 `build/reports/visible-version-build34/verification.json`。

2026-11-18 Build33已交付。主窗口默认内容高度由960点收紧为840点，减少底部留白。小屏幕或展开诊断内容时可滚动。Mac构建、打包脚本检查、签名、只读DMG和模型载荷核验通过。包 `dist/Hearlo-0.2.0-Dual-Model-GPU-Trial-b33-Gravtice.dmg`，SHA256 `c0ecb13d9eb87b0d03ecd09d0563539d91a5e8d1bae7c161c10799a08121fed1`，核验 `build/reports/compact-window-build33/verification.json`。

2026-11-18 Build32已交付。Build31复审的1项P1和1项P2均已处理。完整扫描和已选进程复查在每次Core Audio属性读取前检查取消标志。模拟在PID及播放状态读取中取消后，原生回归确认不再发起后续读取。Worker、Bridge和界面统一用计入系统休眠的CLOCK_MONOTONIC_RAW计算观测及快照年龄。模拟休眠一小时后，原观测过期，导出的当前和历史快照均计入休眠时长。14组相关CTest、Raw10后台、参数校验、当前团队签名和只读DMG均通过。休眠唤醒、飞书退出视频和物理输出切换待实机复测。包 `dist/Hearlo-0.2.0-Dual-Model-GPU-Trial-b32-Gravtice.dmg`，SHA256 `459ec441d5f4b4b5c858600647748a1cf38db914bb402c49cbca26eda441477c`，核验 `build/reports/source-idle-review-build32/verification.json`。

2026-11-18 Build31已交付。Build30复审的1项P1和1项P2均已处理。作废扫描在系统调用之间主动退出。两条仍未退出的扫描占满名额时，已确认接入的路由可短暂等待最新结果。普通回调期限500ms，扫描积压最多额外200ms，须有持续进度报告且上限不滚动。连续两次变更和原连接恢复的回归通过。界面和诊断用系统单调时钟计入Bridge回复耗时，360ms观测再延迟109ms后判为过期。14组相关CTest、Raw10后台、参数校验、当前团队签名和只读DMG均通过。飞书退出视频和物理输出切换待实机复测。包 `dist/Hearlo-0.2.0-Dual-Model-GPU-Trial-b31-Gravtice.dmg`，SHA256 `a64eb681a088fc29bc5fa9309078d9595e189a2185eea3c15a0b5a6af71c8288`，核验 `build/reports/source-idle-review-build31/verification.json`。

2026-11-18 Build30已交付。Build29复审的1项P1和1项P2均已处理。音频进程集合变更后，新扫描可越过正在执行的作废扫描，最多两条并行，旧结果不会发布。受控回归按260ms扫描时序验证了在500ms期限内收到新证据。Worker发送系统单调时钟观测时间，Bridge收件时重算年龄，并用同一时点记录诊断快照。模拟360ms观测再延迟90ms发送，零回调路由未进入运行态。14组相关CTest、Raw10后台、参数校验、当前团队签名和只读DMG均通过。飞书退出视频和物理输出切换待实机复测。包 `dist/Hearlo-0.2.0-Dual-Model-GPU-Trial-b30-Gravtice.dmg`，SHA256 `833ee98b38eceb94604763af4003a87c5cd4140e6779d5e3bd8f2f12f55a4dc7`，核验 `build/reports/source-idle-review-build30/verification.json`。

2026-11-18 Build29已交付。Build28复审的2项P1、2项P2、2项P3均已处理。完整进程扫描与已核验进程的播放状态复查独立运行，进程集合失效时丢弃旧结果。受控测试覆盖两次260ms查询的反例，500ms回调期限保持。已确认空闲的路由可在首帧前停止，也可在输出掉线后以原声切换至备用设备。首次解析处理开关时保存迁移结果，单独切换模型后重启仍启用处理。稳定空闲遵循指标上报间隔，README安装段落已与默认行为一致。14组相关CTest、Raw10后台、仅跟踪文件的参数校验、签名和只读DMG均通过。飞书退出视频和物理设备切换待复测。包 `dist/Hearlo-0.2.0-Dual-Model-GPU-Trial-b29-Gravtice.dmg`，SHA256 `abadf06361ac3e57aae18da82a64f9b35566adb518d6b53200ef3b0e66fc71a3`，核验 `build/reports/source-idle-review-build29/verification.json`。

2026-11-18 Build28已交付：处理Build27审查的4项P1和6项P2。回调停顿时提前复查，进程列表变更前的查询作废，匹配进程无法复核时报告未知。确认无播放时可在首帧前停止，输出预检与启动成功后可切到新设备等待。旧版关闭偏好继续保留，后台临时旁路不写入处理偏好，Raw10默认强力。界面按查询、报告和快照的总年龄判断空闲；交付证据已保存在Git跟踪文档。14组相关CTest、Raw10后台、仅跟踪文件的参数校验、模型载荷、签名和只读DMG均通过。飞书退出视频、实机设备切换待复测。安装包 `dist/Hearlo-0.2.0-Dual-Model-GPU-Trial-b28-Gravtice.dmg`，SHA256 `6d766cf1483fe4f53eb394c083de6162f0d094412f87c9d2bdaf4673b7eb41e7`，核验 `build/reports/source-idle-review-build28/verification.json`。

2026-11-18 Build27已交付：区分所选应用停止播放与真正的回调故障。完整且新鲜的系统音源状态确认空闲时，保持接入并显示中性“等待应用播放”；重新播放可继续原连接。应用仍播放或状态不明时维持原回调监督，后台卡死、格式错误等仍报故障；诊断补充音源状态和回调超时说明。12组相关检查、当前团队签名及只读DMG核验通过；飞书退出视频的实际硬件场景尚未复测，不宣称已在用户机器解决。模型/填充音处理参数同Build23，沿用Build26默认值和窗口；喷麦风噪研究按用户要求暂缓。包 `dist/Hearlo-0.2.0-Dual-Model-GPU-Trial-b27-Gravtice.dmg`；报告 `build/reports/source-idle-build27/RESULTS.md`，核验 `build/reports/source-idle-build27/verification.json`。未自动安装，仍未公证。

2026-11-16 Build26已交付：无保存偏好时默认选择千问GPU＋静音，手动接入才启用；已有模型/强度与明确关闭选择保留，运行中以后台确认状态为准。窗口默认高度820→960点，按屏幕可用高度减40点封顶，小屏/展开详情保留滚动。4项应用状态/偏好/构建脚本/后台恢复检查通过（首次恢复检查缺少测试可执行文件，补齐后通过）；签名和只读DMG核验通过。模型/音频参数同Build23，白底图标同Build25，本轮未重跑模型或实机音频。包 `dist/Hearlo-0.2.0-Dual-Model-GPU-Trial-b26-Gravtice.dmg`；核验 `build/reports/qwen-mute-defaults-build26/verification.json`。未自动安装，仍未公证。

2026-11-16 Build25已交付：图标生成器明确填充不透明纯白底，修正Build24透明外围被系统补成灰色底板的问题。蓝色声波Logo保持；16–1024像素资源、系统显示白底、当前团队签名及只读DMG一致性核验通过。模型和音频源码与Build23一致，未重复模型回放。包 `dist/Hearlo-0.2.0-Dual-Model-GPU-Trial-b25-Gravtice.dmg`，核验 `build/reports/app-icon-white-build25/verification.json`。未自动安装，仍未公证。

2026-11-16 Build24已交付：补齐应用图标，复用蓝色声波Logo，包含16–1024像素图标并接入Info.plist和构建资源。系统图标读取、3项构建脚本测试、当前Developer ID签名及只读DMG核验通过；模型文件和声音处理源码与Build23一致，本轮未重复模型回放。安装包 `dist/Hearlo-0.2.0-Dual-Model-GPU-Trial-b24-Gravtice.dmg`，核验 `build/reports/app-icon-build24/verification.json`。未自动安装，仍未公证。

2026-11-03最新试用包为[Build6](../../dist/Hearlo-0.2.0-Chinese-Trial-b6-Gravtice.dmg)：包含Build5启动诊断修复，并将弱化过渡改为区间内15/30ms平滑曲线，控制恢复保持约10ms。模型、阈值、两档幅度、缓冲和命名空间不变；短目标允许弱化较少。7个代码对象与镜像均由新团队Developer ID签名，20份包内文件一致；43项整轮通过加修订后的短／长目标专测通过，完整内存播放393请求／50条命令通过。[核验](../../build/reports/attenuation-smoothing-20261103/verification.json)保留初次测试假设失败，未公证、未替换活动安装版。真实听感、轻柔效用、后文误伤及AirPods接入尚未验收，不将该补丁当作质量／物理时延通过。

2026-11-03最新诊断补丁：异机AirPods接入失败已通过内置／AirPods的关闭处理对照缩小到输出路径，具体系统错误仍未知。Build5补齐启动错误类别、固定操作和数字状态码，并在本机显示可选技术详情；62个界面状态及28个诊断场景通过，新团队签名与20份包内文件核对通过。可使用[Build5安装包](../../dist/Hearlo-0.2.0-Chinese-Trial-b5-Gravtice.dmg)重现一次后导出新诊断；本补丁未宣称修复AirPods兼容性，模型、音频策略和命名空间未变。见[记录](../../build/reports/startup-diagnostics-b5-20261103.json)。

2026-11-03命名空间调整：主Bundle ID已改为`com.gravtice.hearlo`，其余产品组件均使用`com.gravtice.hearlo.*`；LaunchAgent文件名、Mach服务、检测器XPC名、双方签名校验和打包校验已同步。新团队`2DD2PWDD7Y`的[Build4安装包](../../dist/Hearlo-0.2.0-Chinese-Trial-b4-Gravtice.dmg)已完成44项回归、8组后台XPC及真实检测器RPC验证，7个代码对象含安全时间戳，20份包内文件一致；[详细记录](../../build/reports/namespace-migration-20261103.json)。模型与处理策略不变，新旧虚拟设备均保持防环拒绝。尚未公证／异机运行验收，也未替换本机旧版；覆盖安装前旧版须完整退出停用后台，新App ID需重新授予系统音频和后台权限。

2026-11-03此前异机试用包：已将Build3的完整应用及依赖以新账号的Developer ID Application证书重新签名，Team ID为`2DD2PWDD7Y`，所有7个代码对象含安全时间戳，主Bundle ID保持`com.hearlo.app`，子组件沿用`com.hearlo.*`。另一台Apple芯片Mac（macOS14.2及以上）可使用[新团队试用包](../../dist/Hearlo-0.2.0-Chinese-Trial-b3-DeveloperID.dmg)。20份包内文件与新签名构建一致；应用与后台的动态团队认证要求验证通过，模型和处理策略未改。本包尚未提交公证，Gatekeeper实测为Unnotarized Developer ID，需要按包内说明处理首次打开；尚未完成异机实际运行验收。本机安装版仍为旧团队，未替换。后续构建应显式将`HEARLO_SIGNING_IDENTITY`设为新账号的Developer ID身份，避免复用仍在钥匙串中的旧开发证书。见[签名与打包核验](../../build/reports/chinese-trial-developer-id-20261103.json)。

2026-11-03更新：中文试用Build2已完成本机飞书接入与三段整句轻柔反馈；Build3仅修正模型状态标识和诊断模型类型，已生成[本地签名补丁](../../dist/Hearlo-0.2.0-Chinese-Trial-b3.dmg)，20份包内文件与构建一致，相关三组检查通过。用户已完成Build3重装和启用，20份安装文件、签名、模型摘要及轻柔接入配置核对通过，见[安装记录](../../build/research/chinese-trial-identity-fix-v1/installation-20261103.json)。已知正常词误伤和物理时延、其他完整MVP余项仍保留。

2026-10-19历史：当时安装版已更新为 `dist/Hearlo-Engineering-20261019-r3.dmg` 对应内容，沿用此前修复并加入同权重Gemm计算图。默认构建42项回归、镜像17文件一致性及安装后公开音源实播通过，详见[结果](../../build/research/gemm-engineering-release-v1/RESULTS.md)。旧r2和应用备份保留，仍未公证。

当前为工程验证阶段，效果与物理延迟尚未验收。Build26无保存偏好时预选千问GPU＋静音，接入需手动操作；后台自动恢复仍保持原声。原 PRD 的中英文、规则、三档力度及完整安装要求保持不变。

## 工程包已完成

- [x] r3 检测服务的[禁止联网回放与隐私代码检查](../../build/research/r3-local-privacy-v1/RESULTS.md)：原服务8文件逐字节一致，测试启动器分别限制宿主和服务，3,000包、270个区间与基线一致，12项核验通过。首次限制未传给XPC服务的失败保留。11个源码摘要绑定及现有23个诊断导出场景复查完成；此项只覆盖组件和静态检查，不代替下方完整应用验收。
- [x] 将矩阵图纳入常规构建默认目录并安装r3，镜像与安装版一致；实际默认关闭、开启处理、停止和完全退出验证通过。对应构建、来源及收尾证据见上方r3报告，不将旧版飞书结果自动算作新版验收。

- [x] [单帧矩阵图的独立候选产品](../../build/research/gemm-product-build-v1/RESULTS.md)：42项回归、最终包内原生/XPC、六代码对象签名和候选镜像核验通过。随后[完整路径资源实测](../../build/research/gemm-product-runtime-v1/RESULTS.md)取得约8分钟CPU单核17.14%、RSS峰值218.75MiB，独立暂停/恢复补验通过；首段计划偏差保留。其资源现已纳入上方r3常规构建，完整设备/资源预算和分发验收仍待完成。
- [x] 固定版 r2 镜像已同步并核对，安装说明加入飞书扬声器测试的实际入口。

- [x] 将当前安装版同步为 `dist/Hearlo-Engineering-20261019.dmg`：17 个文件与一小时公开语音验证版本一致，13 项镜像、签名与来源核验通过；无新安装/音频试验，仍未公证。见[镜像结果](../../build/research/full-queue-package-v1/RESULTS.md)。
- [x] 六个产品代码对象使用同团队签名并启用 Hardened Runtime，不增加例外 entitlement。
- [x] 生成含 Applications 快捷入口和中文说明的工程 DMG；校验签名、只读镜像和内容一致性，拒绝缺失来源、未加固来源及覆盖已有输出。
- [x] 本机 Finder 安装到“应用程序”，实际注册后台、认证 XPC 和音频处理运行；暂停、停止、完整退出通过。
- [x] 本机图形卸载、重装及偏好保留；重开处理默认关闭，完整退出后后台注销。
- [x] 用户可选“登录时打开 Hearlo”，读取系统实际状态；关闭界面保留选择，完整退出同时清除登录项和声音后台。2026-10-19 [安装版验证](../../build/research/login-item-v1/RESULTS.md)完成启关、重开及完整退出，42 项回归及 23 项运行核验通过；没有注销或重启本机。
- [x] 从系统登录列表移除 Hearlo：应用运行中同步关闭，约 19 秒后的观察仍未重新注册；应用退出期间移除，重开也保持关闭。两种实际系统操作、其他登录项/后台许可不变及清理共 23 项核对通过，见[系统选择验证](../../build/research/system-login-choice-v1/RESULTS.md)。

2026-10-19 [工程包证据](../../build/research/engineering-package-v1/RESULTS.md)：41 项回归、真实模型回放、九项镜像核验及 30 项安装版核验通过。实播使用公开 AMI 音频，85.632 秒、4,110,336 帧守恒；这不是新的飞书播放验收。开发签名应用保留在“应用程序”，接入和后台均已停止。

## 仍需完成

- [ ] 发布签名流程：新团队Developer ID Application身份与安全时间戳已用于上方试用包；仍需完成公证及附加票据，并验证实际下载隔离状态的异机图形安装和启动。当前试用包未公证，不代表公开分发验收。
- [ ] 全新用户首次配置：解释范围、系统授权允许/拒绝/撤销、后台选择、真实播放及保存；10 名新用户的三分钟配置验收。
- [ ] 实际注销/登录、重启、休眠，以及系统撤销后台运行许可后的行为。系统移除“登录时打开”已有实证；待批准状态和失败处理仍主要由模拟覆盖，不能代替这组系统测试。
- [ ] 中英文默认填充音和至少 20 条代表自定义规则的真实处理及相似负例保护；三档实际效果遵守“误伤优先、可漏处理”，不能以设置界面代替模型验收。
- [ ] 最终只保留验收通过的一条接入路线。若选择 HAL，另完成驱动安装/升级/卸载及路由保护；当前 Tap DMG 未改动旧 HAL 插件。
- [ ] 发布版完整应用隐私和离线运行检查、兼容系统/设备矩阵；检测服务受限回放及代码检查已有上方证据，UI/后台/权限工具/音频路由的联合断网运行和全面持久化检查仍待完成。与 S0/S2/S4 联合完成物理延迟、长时稳定性、故障恢复和用户试用。

公证要求依据 [Apple 分发与公证文档](https://developer.apple.com/documentation/security/notarizing-macos-software-before-distribution)。本机当前只有开发签名身份；本轮没有向 Apple 提交应用、修改系统安全设置或重置用户授权。
