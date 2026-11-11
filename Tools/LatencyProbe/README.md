# 物理延迟测量工具

独立研究工具，用指定物理麦克风回录自有测试进程的低电平信号，对比直连与 Process Tap 固定 100ms 缓冲。它不属于产品运行时，不改变原 `HearloAudioProbe` 的虚拟输入限制。软件与子进程验证已完成；2026-10-19 经用户允许的[首次物理测量](../../build/research/latency-r3-preflight-v1/RESULTS.md)及2026-10-21获授权的[20%音量复测](../../build/research/latency-r3-retest-v2/RESULTS.md)均在直连基线因20/20信号相关度不足而停止，尚无有效物理延迟值。第二次已恢复测前音量，后续先做信号/匹配的离线机制检查，不循环录制。

2026-10-21[固定声道离线对照](../../build/research/latency-matcher-channel-audit-v1/RESULTS.md)已完成960次匹配：窄带滤波可漏检真实信号，回声变化可使部分接受的配对偏约8ms；这些回声组仍未满足20对全有效的整轮门槛。160次负控制全部拒绝。原算法和门槛未改，本轮未使用设备，不能将合成机制当作实际失败根因；下一步先准备分时窗的背景/信号诊断，再决定新的物理方案。

后续[固定1–6kHz离线对照](../../build/research/latency-bandpass-audit-v1/RESULTS.md)验证了低频背景抑制机制：模拟有色噪声条件0/120→120/120有效配对，480次负控制全部拒绝。但23个部分接受配对仍有约8ms回声偏差，未满足事前替换条件。现已作为[补充标量诊断接入](../../build/research/latency-band-diagnostics-v1/RESULTS.md)，**不替换正式计时**；38项测试和1,520条结果一致性核对通过。随后[同份回录的实机对照](../../build/research/latency-band-direct-diagnostic-v1/RESULTS.md)完成：原始与滤波匹配均0/3有效，按事前条件停止这一预处理分支，不继续扫频带或重复采集；物理延迟仍未验证。

2026-10-21用户明确表示“允许 类似的都允许，不需要再确认”，已记录[持续授权](../../build/reports/latency-diagnostic-authorization-20261021.json)。同范围短时诊断直接执行，不再逐次询问：内置麦克风约6秒、三个−40dBFS自有信号、内置扬声器临时20%并恢复执行前音量，输入增益不变，回录仅在内存分析，不保存或上传，不启动Tap或模型。新诊断仍须有明确检验目的与停止条件，不盲目重复失败配置。此前“每次另行取得单次许可”的要求不再适用于此范围；完整两轮测量等范围变化另行依据实际授权判断。

随后[声源及设备控制核对](../../build/research/latency-source-audit-v1/RESULTS.md)读取系统20%时的实际输出分贝属性为−35.102dB，转换getter返回−50.8dB，两者不一致，不用转换值推算物理声压。在相同峰值/音量及总时长下完成一次[三固定短音诊断](../../build/research/latency-tone-path-diagnostic-v1/RESULTS.md)：2/4kHz的目标幅度分别为邻频对照31/64倍，1kHz仅2.79倍，全部三个满足的事前条件未通过，整轮保留不确定并停止。20组离线检查、21组执行/恢复核验通过；没有把纯音周期峰用于计时，也未改原匹配算法。

进一步的[固定编码载波离线对照](../../build/research/latency-coded-carrier-audit-v1/RESULTS.md)已停止：1,840条观察中480条负控制全部拒绝，但两档采样率的无噪声基线均只有18/20对。两个编号在约10/36ms的自身相关旁峰触发严格歧义拒绝，独立重算一致。候选不进入实机、不替换本工具；本轮没有音频I/O或调音量。

2026-10-23另做[原PN的固定2–4kHz源滤波](../../build/research/latency-source-concentration-v1/RESULTS.md)，接收器及0.6/1.5门槛保持不变。编号分离预检通过，但强有色噪声配对从40/40降至0/40；相同峰值下接收信号能量明显减少，仍有25个部分配对的回声误差。固定配置已停止，不接入本工具、不进行实机采集或扫参，物理延迟仍未验证。

## 构建与只读检查

```sh
cmake -S . -B build/latency-measurement-debug -DCMAKE_BUILD_TYPE=Debug
cmake --build build/latency-measurement-debug --parallel 4
ctest --test-dir build/latency-measurement-debug --output-on-failure
.venv/bin/python Tests/LatencyMeasurementTests.py -v
.venv/bin/python Tests/LatencyDiagnosticsTests.py -v
.venv/bin/python Tests/LatencyRunnerTests.py -v
```

物理测量前，使用本人的有效开发签名身份设置 `HEARLO_SIGNING_IDENTITY`，再签名单独的测量 App。当前本机产物已有开发签名；这不是 Developer ID 分发签名或公证。

```sh
codesign --force --sign "$HEARLO_SIGNING_IDENTITY" --timestamp=none --options runtime \
  --entitlements Tools/LatencyProbe/Entitlements.plist \
  build/latency-measurement-debug/HearloLatencyProbe.app
codesign --verify --strict build/latency-measurement-debug/HearloLatencyProbe.app
.venv/bin/python Tools/measure_latency.py inspect \
  --input BuiltInMicrophoneDevice --output BuiltInSpeakerDevice
```

`inspect` 只读取设备属性和系统授权状态，不申请新授权，不启动采集或播放。系统已有麦克风授权不等于用户已同意本次测量。

## 短时直连诊断

2026-10-21已增加 `diagnose` 入口并通过离线测试。当前上述范围已获持续授权，只播放三个原编号信号，生成信号总长5.6秒，单轮直连，不启动Tap或模型。报告的 `diagnostic_capture_complete` 和退出0只表示采集/分析完成；即使标记无效也保留诊断，不产生配对百分位，不代表延迟通过。输入损坏、时间线错误等仍失败退出。此命令不调节系统音量。

```sh
.venv/bin/python Tools/measure_latency.py diagnose \
  --input BuiltInMicrophoneDevice --output BuiltInSpeakerDevice \
  --allow-microphone --report build/reports/latency-direct-diagnostic.json
```

两种采集模式都增加 `signal_diagnostics`：用源硬件时间线定位首个信号前750至250ms的背景段，以及每个标记前50至后1000ms的搜索范围加完整标记尾部。分别记录电平、去直流RMS、四个频段（0–300、300–1000、1000–3400、3400Hz至Nyquist）的Hann窗能量RMS，以及窗口内最大64ms去直流RMS。频段值是窗口化估计，不要求其平方和等于未加窗RMS平方；最大窗口可能选中背景干扰，不输出其“到达时间”。

每个信号同时用 `marker_id XOR 32768` 的错误编号做相同搜索，报告正确/错误编号各自原始相关峰处的归一化相关度及差值；这是单个负控制，不是误接受概率或新的放行条件。窗口/背景RMS比也不是信噪比，背景为零时返回空；缺少完整窗口明确为不可用，不截短或补零。只有标量和窗口坐标进入报告，不保存PCM或频谱数组，原0.6/1.5门槛不变。已完成[35项离线验证](../../build/research/latency-window-diagnostics-v1/RESULTS.md)及一次获授权的[三信号实机诊断](../../build/research/latency-direct-diagnostic-v1/RESULTS.md)：5.653秒回录正常结束、音量恢复，但三信号仍全被拒绝，窗口/背景RMS比约0.959–1.018、正确/错误编号无一致相关优势，约96.7%–96.8%带窗能量低于1kHz。无有效物理延迟，原配置不循环采集；后续固定频带离线及实机对照见本页开头。

新增 `signal_diagnostics.bandpass` 记录固定1–6kHz/257抽头Hann FIR和 `timing_qualified: false`；每条标记的 `bandpass` 只保存正确/错误编号的状态、相关度、主次峰比、极性及相关度差，不保存滤波匹配位置或延迟。输入每轮只滤波一次，缺少完整滤波支持或原始匹配窗口削波仍拒绝。两种诊断来自同一份回录，滤波成功不会覆盖原始标记状态、触发处理轮或生成合格延迟。

## 经用户明确允许后实测

运行前核对执行范围是否已有用户授权；上述短时诊断直接沿用持续授权，不重复询问。保持扬声器音量、设备位置和环境稳定；低电平信号未检出时报告失败，不自动提高音量或放宽匹配门槛。本工具不会自行调整系统音量，外层执行器按授权临时调整并恢复。以下完整两轮命令包含Tap与更长采集，并非上述短时诊断。

```sh
.venv/bin/python Tools/measure_latency.py run \
  --input BuiltInMicrophoneDevice --output BuiltInSpeakerDevice \
  --allow-microphone --report build/reports/latency-built-in-tap.json
```

默认 Tap 使用已有签名的 `build/s0-candidate-20261017/HearloAudioProbe.app`，可用 `--tap-probe` 指定其他已核验探针；`--capture-probe` 可指定测量 App 路径。报告路径必须是新文件。

两轮各约 31 秒、各 20 个不同编号的 64ms 信号，间隔 1.5 秒，峰值固定为 -40dBFS。只捕获本工具自身生成声音的进程，Tap 由现有独立看门狗监督。第一轮缺少任何有效信号时停止，不继续开启第二轮。正常退出由监督器终止子进程，超时后才强制清理本次创建的进程组。

麦克风 PCM 仅存在于预分配内存和匿名管道中，分析结束清零；原生工具拒绝将采集输出直接写入普通文件。临时文件仅包含可重建的生成测试信号，退出时清理。JSON 报告包含设备、时钟诊断、信号匹配和成对延迟，不含回录 PCM、转写或模型特征。工具没有网络请求，也不修改默认设备、设备格式、音量或系统 HAL 安装。

每轮报告新增 `input_levels`：全程输入的RMS、绝对峰值、直流均值、非零采样数及绝对值≥0.999的采样数，幅度以数字满幅1为单位。这些只用于区分全零、低电平、较强背景或接近满幅的线索；不是已测声压或信噪比，不参与相关度/延迟放行。旧首测没有这些字段，不能补造其输入电平或据此确定失败根因。20%音量复测已得到RMS约−65.63dBFS、峰值约−51.10dBFS的非零输入，无接近满幅采样；仍无有效信号匹配和物理延迟值。

## 测量口径与失败条件

使用 `AudioDeviceIOProc` 的输入/输出数据时间戳，记录每个回调的样本坐标和 host ticks。[Apple 的定义](https://developer.apple.com/documentation/coreaudio/audiodeviceioproc?language=objc)区分了数据对应的硬件时间与包含调度迟到的回调启动时间；工具不以进程启动或 `mach_absolute_time()` 调用时刻代替数据时间。

- 转换 mach ticks 时保留整数运算，先扣除大时间原点；以相邻回调的时间锚点映射每个信号的源、到达时刻。
- 缺少有效时间戳、样本缺口/重复、主机时钟倒退、相邻时间偏差超过两个标称采样周期或全程漂移超过 1000ppm 时拒绝测量。这些界限是本工具的有效性检查，不是已证实的设备精度。
- 归一化相关需达到 0.6，主峰需至少为距离其 2ms 外次峰的 1.5 倍；错配、重复到达、搜索边缘、削波、负延迟与不足的采样范围分别报错。搜索范围为源时刻前 50ms 至后 1000ms，不自动裁掉缺失范围。
- 对相同编号先计算 `processed - direct`，再报告 20 对差值的 P50/P95/P99。任何一对缺失或无效时保留原分母，不对剩余子集给出分位数。

当前只接受同为 44.1/48kHz、64～2048 帧回调的独立物理输入/输出设备；不接受聚合、虚拟或双工设备，不自行重采样。内置设备的只读检查为 48kHz、512 帧；44.1kHz 仅完成软件验证。

报告中的时差以自有源输出硬件时间为参考，包含声学回录路径；它不是会议上下行的绝对嘴到耳延迟。即使本配置测量成功，也只能说明自有源、该设备、该模式下的结果。三款会议 App、HAL 路线、AirPods/双工、设备切换、AEC、故障声学恢复和其他配置仍须独立验证；`physical_latency_verified` 与 `mvp_latency_qualified` 保持 false，不代替完整 S0 验收。

无设备测试覆盖已知 0～900ms 延迟、两种采样率、独立时钟漂移、数据失效与成对统计；原生缓冲测试经过 ASan/UBSan。完整子进程夹具生成直连 70ms、处理后 170ms 的数据，验证 20 对均为新增 100ms，并检查截断管道、显式授权开关和子进程回收。夹具结果不是真实麦克风测量。
