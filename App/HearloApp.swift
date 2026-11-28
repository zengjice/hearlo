import AppKit
import SwiftUI

@main
struct HearloApp: App {
    @State private var model = AppModel(resourceSampler: { HearloProcessResources() })

    var body: some Scene {
        Window("Hearlo", id: "settings") {
            ScrollView { SettingsContent(model: model) }
                .frame(width: 470, height: min(840, (NSScreen.main?.visibleFrame.height ?? 880) - 40))
        }
        .windowResizability(.contentSize)

        MenuBarExtra(model.state?.effectSample?.recording == true ? "Hearlo · 录" : "Hearlo",
                     systemImage: model.state?.effectSample?.recording == true ? "record.circle" : "waveform.circle") {
            MenuContent(model: model)
        }
        .menuBarExtraStyle(.window)
    }
}

private struct StatusContent: View {
    let model: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Image(systemName: "waveform.circle.fill")
                    .font(.title2)
                    .foregroundStyle(.tint)
                Text("Hearlo").font(.title2.bold())
                Spacer()
                if let version = Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String,
                   let build = Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String {
                    Text("\(version) · Build \(build)")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .accessibilityIdentifier("hearlo.version")
                }
                Text("工程试用")
                    .font(.caption)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 4)
                    .background(.quaternary, in: .capsule)
            }
            if let sample = model.state?.effectSample, sample.recording {
                Label(sample.state == "ending" ? "已标记问题，补录10秒后停止" : "诊断录音中 · 保留本次全部片段", systemImage: "record.circle")
                    .font(.callout).foregroundStyle(.red)
                HStack {
                    Button("标记刚才问题", action: model.markEffectSample)
                        .disabled(sample.state != "capturing" || model.samplingCommandPending)
                    Button("停止并导出…", action: model.stopAndExportEffectSample)
                        .disabled(sample.state == "preparing" || model.samplingCommandPending)
                }
            }
            Text(model.statusText).font(.headline)
                .accessibilityIdentifier("hearlo.status")
            if let health = model.processingHealth {
                Label(health.title, systemImage: health.attention ? "exclamationmark.triangle" : "waveform.path")
                    .font(.callout)
                    .foregroundStyle(health.attention ? Color.orange : Color.primary)
                    .accessibilityIdentifier("hearlo.processingHealth")
                Text(health.detail).font(.caption).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if let message = model.message {
                Text(message).font(.callout).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if let notice = model.state?.notice {
                Text(notice).font(.callout).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if let message = model.settingsMessage {
                Text(message).font(.callout).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if let message = model.loginItem.message {
                Text(message).font(.callout).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if model.state?.phase == "failed" {
                Text(model.routeFailureMessage ?? "声音接入失败，请导出诊断信息。")
                    .font(.callout).foregroundStyle(.secondary)
                if let error = model.state?.error, !error.isEmpty {
                    DisclosureGroup("技术详情") {
                        Text(error).font(.caption).textSelection(.enabled)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
            }
        }
    }
}

private struct RouteActions: View {
    let model: AppModel

    var body: some View {
        HStack {
            if model.routeActive {
                Button(model.state?.processingRequested == true ? "暂停处理" : "启用\(model.processingLabel)",
                       action: model.toggleProcessing)
                    .disabled(model.busy || model.switching || model.state?.phase != "running")
            } else {
                Button("接入所选应用", action: model.start)
                    .buttonStyle(.borderedProminent)
                    .disabled(!model.canStart || !model.audioPermission.hasCompletedRequest)
            }
            if model.canStop {
                Button("停止接入", action: model.stop).disabled(model.busy && !model.serviceRecoveryActive)
            }
            if model.busy { ProgressView().controlSize(.small) }
        }
        if model.canRestartService {
            Button("重启声音后台", action: model.restartService)
        }
        if model.routeActive && model.state?.probe.analysis?.detector?.state == "failed" && model.state?.recovery == "exhausted" {
            Button("重新尝试处理", action: model.retryProcessing).disabled(model.busy || model.switching)
        }
    }
}

private struct AudioPermissionContent: View {
    let model: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(model.audioPermission.message)
                .font(.callout).foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            HStack {
                if model.audioPermission.isBusy {
                    ProgressView().controlSize(.small)
                    Button("取消等待", action: model.audioPermission.cancel)
                        .disabled(model.audioPermission.state == .cancelling)
                } else {
                    Button("设置系统音频权限", action: model.requestAudioPermission)
                        .disabled(!model.canRequestAudioPermission)
                }
            }
        }
    }
}

private struct ProcessingModePicker: View {
    let model: AppModel

    var body: some View {
        if model.supportsQwen {
            Picker("处理模型", selection: Binding(get: { model.activeModel }, set: model.setModel)) {
                ForEach(DetectorModel.allCases, id: \.self) { choice in Text(choice.title).tag(choice) }
            }
            .pickerStyle(.segmented)
            .disabled(!model.canChangeProcessingMode)
        }
        if let runtime = model.runtimeDescription {
            Text(runtime).font(.caption).foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        Picker(model.routeActive ? "实验处理方式" : "接入后的处理方式",
               selection: Binding(get: { model.processingMode }, set: model.setProcessingMode)) {
            ForEach(model.processingModes, id: \.self) { mode in
                Text(mode.title).tag(mode)
            }
        }
        .pickerStyle(.segmented)
        .disabled(!model.canChangeProcessingMode)
        if model.processingModes.contains(.mute) {
            Text("轻柔、强力会降低音量；静音在命中区间两端短暂过渡后变成无声，保留时长，不拼接后面的语音。")
                .font(.caption).foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }
}

private struct SettingsContent: View {
    @Bindable var model: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 20) {
            StatusContent(model: model)
            Text("只调整你听到的声音。麦克风上行保持原样。")
                .foregroundStyle(.secondary)

            if !model.routeActive { AudioPermissionContent(model: model) }

            if !model.serviceEnabled {
                VStack(alignment: .leading, spacing: 10) {
                    Text("允许后台运行后，关闭菜单窗口也能保持声音转发。")
                        .font(.callout)
                    if model.approvalRequired {
                        Button("打开后台运行设置", action: model.openBackgroundSettings)
                    } else {
                        Button("启用后台服务", action: model.enableService)
                            .buttonStyle(.borderedProminent)
                            .disabled(model.audioPermission.isBusy)
                    }
                }
            }

            VStack(alignment: .leading, spacing: 12) {
                Picker("接收声音的应用", selection: $model.selectedApplication) {
                    Text("请选择应用").tag("")
                    ForEach(model.applications) { app in Text(app.name).tag(app.path) }
                }
                .disabled(model.routeActive || model.busy)
                Button("选择其他应用…", action: model.chooseApplication)
                    .disabled(model.routeActive || model.busy)
                Picker("首选输出", selection: $model.selectedOutput) {
                    Text(model.outputs.isEmpty ? "尚无可用输出" : "请选择输出").tag("")
                    if model.selectedOutputUnavailable {
                        Text("所选设备暂不可用").tag(model.selectedOutput)
                    }
                    ForEach(model.outputs) { output in Text(output.name).tag(output.uid) }
                }
                .disabled(model.switching || model.busy || !model.serviceEnabled)
                HStack {
                    Button("刷新输出设备", action: model.refreshOutputs).disabled(!model.serviceEnabled || model.busy)
                    if model.routeActive {
                        Button(model.outputActionTitle, action: model.switchOutput).disabled(!model.canSwitch)
                    }
                }
                if model.routeActive, let name = model.currentOutputName {
                    Text("当前输出：\(name)").font(.caption).foregroundStyle(.secondary)
                }
            }
            .padding(16)
            .background(.quaternary, in: .rect(cornerRadius: 12))

            VStack(alignment: .leading, spacing: 8) {
                ProcessingModePicker(model: model)
                Text(model.processingNotice)
                    .font(.caption).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            RouteActions(model: model)
            VStack(alignment: .leading, spacing: 6) {
                Toggle("登录时打开 Hearlo", isOn: Binding(
                    get: { model.loginItem.isRequested }, set: model.setLaunchAtLogin))
                    .disabled(model.busy || model.audioPermission.isBusy)
                if model.loginItem.approvalRequired {
                    Text("登录启动尚未获准，请在系统设置中允许。")
                        .font(.caption).foregroundStyle(.secondary)
                    Button("打开登录项设置", action: model.openBackgroundSettings)
                }
                Text("声音后台独立运行；关闭此项不会停止当前接入。完全退出会同时关闭登录启动和后台。")
                    .font(.caption).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Divider()
            Button("导出诊断信息…", action: model.exportDiagnostics)
                .disabled(model.exportingDiagnostics)
            if let message = model.diagnosticsMessage {
                Text(message).font(.caption).foregroundStyle(.secondary)
            }
            DisclosureGroup("诊断录音（包含音频）") {
                VStack(alignment: .leading, spacing: 8) {
                    Text("试用前开启一次，持续保存本次全部原声、处理后声音和处理明细，不滚动清除。听到问题后点“标记刚才问题”，补录10秒后停止；要录完整场会议，请结束时再停止并导出。不采集麦克风，不上传。")
                        .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    HStack {
                        Button("开启诊断录音") { model.setEffectSampling(true) }
                            .disabled(model.state?.phase != "running" || model.busy || model.samplingCommandPending ||
                                model.exportingSample || model.state?.effectSample?.inProgress == true)
                        Button("导出录音包…", action: model.exportEffectSample)
                            .disabled(model.state?.effectSample?.exportable != true || model.exportingSample || model.samplingCommandPending)
                    }
                    if let sample = model.state?.effectSample {
                        switch sample.state {
                        case "preparing": Text("正在准备诊断录音…").font(.caption)
                        case "capturing", "ending":
                            Text("已保存\(Double(sample.retainedFrames ?? 0) / 48000, specifier: "%.1f")秒（\(sample.retainedSegments ?? 0)段），\(Double(sample.retainedBytes ?? 0) / 1048576, specifier: "%.1f")MiB；当前段\(Double(sample.frames ?? 0) / 48000, specifier: "%.1f")秒")
                                .font(.caption).foregroundStyle(.secondary)
                        case "saving": Text("录音已停止，正在整理文件…").font(.caption)
                        case "ready": Text("录音已停止，可导出全部保留片段。请在完全退出前导出。").font(.caption)
                        case "failed": Text(sample.error ?? "录音中断，可导出已保存的片段。").font(.caption).foregroundStyle(.red)
                        default: EmptyView()
                        }
                    }
                    TextField("问题描述（可选，如漏处理、误压后面的词）", text: Binding(get: { model.sampleNote }, set: { model.sampleNote = $0 }))
                    Text("录音会持续占用磁盘，约70–85MiB/分钟；空间不足时停止并保留已录片段。再次开启会替换当前未导出的录音，请先导出；已导出的ZIP可保留多份。关闭界面或切换音频设备会结束录音。")
                        .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    if let message = model.sampleMessage { Text(message).font(.caption).foregroundStyle(.secondary) }
                }.padding(.top, 6)
            }
            HStack {
                Button("退出界面，保持原声", action: model.closeInterface)
                    .disabled(model.serviceRecoveryActive)
                Spacer()
                Button("完全退出并停用后台", action: model.stopAndQuit).disabled(model.busy && !model.serviceRecoveryActive)
            }
            .font(.callout)
        }
        .padding(24)
        .frame(width: 470)
    }
}

private struct MenuContent: View {
    let model: AppModel
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            StatusContent(model: model)
            if !model.routeActive && !model.audioPermission.hasCompletedRequest { AudioPermissionContent(model: model) }
            ProcessingModePicker(model: model)
            RouteActions(model: model)
            Divider()
            Button("应用与声音设置…") {
                openWindow(id: "settings")
                NSApplication.shared.activate(ignoringOtherApps: true)
            }
            Button("退出界面，保持原声", action: model.closeInterface)
                .disabled(model.serviceRecoveryActive)
            Button("完全退出并停用后台", action: model.stopAndQuit).disabled(model.busy && !model.serviceRecoveryActive)
        }
        .padding(18)
        .frame(width: 310)
    }
}
