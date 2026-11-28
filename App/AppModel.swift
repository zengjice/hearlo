import AppKit
import Foundation
import Observation
import ServiceManagement
import UniformTypeIdentifiers

enum ProcessingMode: String, CaseIterable {
    case off, gentle, strong, mute
    var title: String {
        switch self { case .off: "关闭"; case .gentle: "轻柔"; case .strong: "强力"; case .mute: "静音" }
    }
    var strength: ProcessingStrength? { ProcessingStrength(rawValue: rawValue) }
}

struct BridgeState: Decodable, Sendable {
    struct Probe: Decodable, Sendable {
        struct Analysis: Decodable, Sendable {
            struct Detector: Decodable, Sendable {
                struct Timing: Decodable, Sendable { let model: String?; let backend: String? }
                let state: String
                let requestTiming: Timing?
                enum CodingKeys: String, CodingKey { case state; case requestTiming = "request_timing" }
            }
            let detector: Detector?
        }
        let analysis: Analysis?
    }
    let phase: String
    let error: String?
    let application: String
    let outputUID: String
    let preferredOutputUID: String
    let processingRequested: Bool
    let processingStrength: ProcessingStrength
    let processingModel: DetectorModel?
    let waitingForSource: Bool
    let hasAudio: Bool
    let recovery: String
    let switching: Bool
    let notice: String?
    let probe: Probe
    let effectSample: EffectSampleState?
    enum CodingKeys: String, CodingKey {
        case phase, error, application, probe, recovery, switching, notice
        case effectSample = "effect_sample"
        case outputUID = "output_uid", processingRequested = "processing_requested"
        case preferredOutputUID = "preferred_output_uid"
        case processingStrength = "processing_strength", processingModel = "processing_model"
        case waitingForSource = "waiting_for_source", hasAudio = "has_audio"
    }
}

struct AudioOutput: Decodable, Identifiable, Sendable {
    let uid: String
    let name: String
    let defaultOutput: Bool
    var id: String { uid }
    enum CodingKeys: String, CodingKey { case uid, name; case defaultOutput = "default_output" }
}

struct TargetApplication: Identifiable, Equatable {
    let path: String
    let name: String
    var id: String { path }
}

@Observable @MainActor
final class AppModel {
    private enum ServiceAction { case restart, stop, quit }
    private var serviceAction: ServiceAction?
    @ObservationIgnored private var automaticRestartUsed = false
    @ObservationIgnored private var awaitingTimeoutConfirmation = false
    let audioPermission: SystemAudioPermission
    let loginItem: LoginItem
    var selectedApplication: String {
        didSet { defaults.set(selectedApplication, forKey: "selectedApplication") }
    }
    var selectedOutput: String
    private var experimentalProcessing: Bool
    var processingLabel: String {
        if activeModel == .qwen { return "千问 GPU 实验处理" }
        return Bundle.main.object(forInfoDictionaryKey: "HearloModelKind") as? String == "mfa-linear"
            ? "中文试用处理" : "英文实验处理"
    }
    var runtimeDescription: String? {
        guard routeActive, state?.processingRequested == true else { return nil }
        let detector = state?.probe.analysis?.detector
        if detector?.state == "configuring" {
            return activeModel == .qwen ? "正在加载千问 GPU，首次加载可能需要数十秒；当前保持原声。" : "正在加载轻量模型；当前保持原声。"
        }
        guard ["ready", "idle", "warming"].contains(detector?.state ?? "") else { return nil }
        switch detector?.requestTiming?.backend {
        case "ggml-metal-f32": return "实际后端：Metal GPU（音频编码器）· CPU（检测头）"
        case "onnx-cpu": return "实际后端：CPU（轻量模型）"
        default: return nil
        }
    }
    var processingNotice: String {
        if activeModel == .qwen { return "千问使用本机 GPU，主要尝试处理中文“呃、额”。加载和切换时保持原声；可能因处理不及时而漏处理，效果与实时延迟仍在试用验证。" }
        if Bundle.main.object(forInfoDictionaryKey: "HearloModelKind") as? String == "mfa-linear" {
            return "主要尝试处理中文“呃、额”。可能漏处理或影响正常词；英文夹杂、“嗯”和自定义词尚未验证。可随时暂停，恢复原声。"
        }
        return "当前效果尚未达标，可能漏处理或误处理；中文和自定义词语尚不可用。建议先用测试音频体验。"
    }
    private(set) var selectedModel: DetectorModel
    let supportsQwen: Bool
    private let strongOnly: Bool
    var processingModes: [ProcessingMode] { strongOnly ? [.off, .strong] : ProcessingMode.allCases }
    var activeModel: DetectorModel { routeActive ? state?.processingModel ?? .light : selectedModel }
    private(set) var selectedStrength: ProcessingStrength
    private(set) var applications: [TargetApplication] = []
    private(set) var outputs: [AudioOutput] = []
    private(set) var state: BridgeState?
    private(set) var busy = false
    private(set) var message: String?
    private(set) var settingsMessage: String?
    private(set) var serviceEnabled = false
    private(set) var approvalRequired = false
    private(set) var exportingDiagnostics = false
    private(set) var diagnosticsMessage: String?
    private(set) var samplingCommandPending = false
    private var pendingSampleExportID: String?
    private(set) var exportingSample = false
    private(set) var sampleMessage: String?
    var sampleNote = ""
    @ObservationIgnored private let service: SMAppService
    @ObservationIgnored private let client: BridgeClient
    @ObservationIgnored private let defaults: UserDefaults
    @ObservationIgnored private let routeURL: URL
    @ObservationIgnored private let serviceStatus: () -> SMAppService.Status
    @ObservationIgnored private let unregisterService: @MainActor () async throws -> Void
    @ObservationIgnored private let registerService: @MainActor () throws -> Void
    @ObservationIgnored private let terminateApplication: @MainActor () -> Void
    @ObservationIgnored private var polling: Task<Void, Never>?
    @ObservationIgnored private var readingState = false
    @ObservationIgnored private var readingOutputs = false
    @ObservationIgnored private var routeToSave: SavedRoute?
    @ObservationIgnored private var stateGeneration: UInt64 = 0
    @ObservationIgnored private var diagnosticSnapshot: DiagnosticSnapshot?
    @ObservationIgnored private var lastActiveDiagnosticSnapshot: DiagnosticSnapshot?
    var processingHealth: ProcessingHealth? {
        guard state != nil, !busy else { return nil }
        return diagnosticSnapshot?.processingHealth()
    }
    @ObservationIgnored private let resourceSampler: () -> [String: Any]?

    init(client: BridgeClient = BridgeClient(), defaults: UserDefaults = .standard,
         routeURL: URL = SavedRoute.fileURL, serviceStatus: (() -> SMAppService.Status)? = nil,
         automaticallyRefresh: Bool = true, audioPermission: SystemAudioPermission = SystemAudioPermission(),
         loginItem: LoginItem = LoginItem(),
         resourceSampler: @escaping () -> [String: Any]? = { nil }, qwenAvailable: Bool? = nil, modelKind: String? = nil,
         unregisterService: (@MainActor () async throws -> Void)? = nil,
         registerService: (@MainActor () throws -> Void)? = nil,
         terminateApplication: @escaping @MainActor () -> Void = { NSApplication.shared.terminate(nil) }) {
        let service = SMAppService.agent(plistName: "com.gravtice.hearlo.bridge.plist")
        self.service = service
        self.client = client
        self.defaults = defaults
        self.routeURL = routeURL
        self.serviceStatus = serviceStatus ?? { service.status }
        self.unregisterService = unregisterService ?? { try await service.unregister() }
        self.registerService = registerService ?? { try service.register() }
        self.terminateApplication = terminateApplication
        self.audioPermission = audioPermission
        self.loginItem = loginItem
        self.supportsQwen = qwenAvailable ?? (Bundle.main.object(forInfoDictionaryKey: "HearloQwenMetal") as? String == "ON")
        self.strongOnly = (modelKind ?? Bundle.main.object(forInfoDictionaryKey: "HearloModelKind") as? String) == "raw10"
        self.resourceSampler = resourceSampler
        _ = resourceSampler()
        selectedApplication = defaults.string(forKey: "selectedApplication") ?? ""
        selectedOutput = defaults.string(forKey: "selectedOutput") ?? ""
        let savedModel = DetectorModel(rawValue: defaults.string(forKey: "detectorModel") ?? "")
        let savedStrength = ProcessingStrength(rawValue: defaults.string(forKey: "processingStrength") ?? "")
        selectedModel = supportsQwen ? savedModel ?? .qwen : .light
        selectedStrength = strongOnly ? .strong : savedStrength ?? .mute
        // Before processingEnabled existed, launching the app always started with processing off.
        if let enabled = defaults.object(forKey: "processingEnabled") as? Bool {
            experimentalProcessing = enabled
        } else {
            let enabled = savedModel == nil && savedStrength == nil
            experimentalProcessing = enabled
            defaults.set(enabled, forKey: "processingEnabled")
        }
        for path in ["/Applications/Lark.app", "/Applications/zoom.us.app", "/Applications/TencentMeeting.app", selectedApplication] {
            addApplication(path)
        }
        if selectedApplication.isEmpty { selectedApplication = applications.first?.path ?? "" }
        if automaticallyRefresh {
            polling = Task { [weak self] in
                while !Task.isCancelled {
                    self?.refresh()
                    try? await Task.sleep(for: .seconds(1))
                }
            }
        }
    }

    deinit { polling?.cancel() }

    var routeActive: Bool { state.map {
        $0.switching || ["restoring", "starting", "waiting_for_source", "running", "stopping", "reconnecting"].contains($0.phase)
    } ?? false }
    var processingMode: ProcessingMode {
        let enabled = routeActive ? state?.processingRequested == true : experimentalProcessing
        guard enabled else { return .off }
        let strength = routeActive ? state?.processingStrength ?? selectedStrength : selectedStrength
        return ProcessingMode(rawValue: strength.rawValue) ?? .off
    }
    var canChangeProcessingMode: Bool {
        !busy && !audioPermission.isBusy && !switching && (!routeActive || state?.phase == "running")
    }
    var switching: Bool { state?.switching == true }
    var canSwitch: Bool {
        !busy && !switching && state?.phase == "running" && !selectedOutput.isEmpty &&
            (selectedOutput != state?.outputUID || selectedOutput != state?.preferredOutputUID)
    }
    var selectedOutputUnavailable: Bool { !selectedOutput.isEmpty && !outputs.contains { $0.uid == selectedOutput } }
    var outputActionTitle: String {
        selectedOutput == state?.outputUID && selectedOutput != state?.preferredOutputUID ? "设为首选输出" : "切换输出"
    }
    var currentOutputName: String? { outputs.first { $0.uid == state?.outputUID }?.name }
    var canStart: Bool { serviceEnabled && state != nil && !busy && !audioPermission.isBusy && !routeActive && !selectedApplication.isEmpty && !selectedOutput.isEmpty }
    var canRequestAudioPermission: Bool {
        !busy && !audioPermission.isBusy && !routeActive &&
            (serviceStatus() != .enabled || state?.phase == "stopped" || state?.phase == "failed")
    }
    var serviceRecoveryActive: Bool { serviceAction != nil }
    var canStop: Bool { serviceRecoveryActive || (serviceEnabled && state?.phase != "stopped") }
    var canRestartService: Bool {
        serviceEnabled && state == nil && message != nil && !busy && !audioPermission.isBusy
    }
    var statusText: String {
        if let serviceAction { return serviceAction == .restart ? "正在重启声音后台" : "正在停止声音后台" }
        if approvalRequired { return "等待允许后台运行" }
        if !serviceEnabled { return "后台服务未启用" }
        guard let state else { return "正在连接声音后台" }
        if state.phase == "reconnecting" { return "正在恢复声音输出" }
        if state.switching { return "正在切换输出" }
        if state.phase == "failed" { return "声音接入已停止" }
        if state.phase == "stopping" { return "正在恢复直接播放" }
        if state.phase == "restoring" { return "正在恢复原声连接" }
        if state.phase == "waiting_for_source" { return "等待应用播放" }
        if state.phase == "starting" { return "正在连接声音" }
        if state.phase == "stopped" { return "尚未接入声音" }
        let hasAudio = !state.waitingForSource && state.hasAudio
        let playbackStatus = hasAudio ? "原声播放" : "等待应用声音"
        if !state.processingRequested { return playbackStatus }
        if state.recovery == "waiting" || state.recovery == "retrying" { return "正在重试处理 · \(playbackStatus)" }
        switch state.probe.analysis?.detector?.state {
        case "failed": return "处理暂不可用 · \(playbackStatus)"
        case "configuring", "warming": return "正在准备处理 · \(playbackStatus)"
        case "ready": return hasAudio ? "\(processingLabel)已开启" : playbackStatus
        default: return playbackStatus
        }
    }

    var routeFailureMessage: String? {
        guard state?.phase == "failed" else { return nil }
        return DiagnosticSnapshot.routeFailureMessage(state?.error)
    }

    private func addApplication(_ path: String) {
        guard !path.isEmpty, let bundle = Bundle(path: path), bundle.executableURL != nil,
              !applications.contains(where: { $0.path == bundle.bundlePath }) else { return }
        let name = (bundle.object(forInfoDictionaryKey: "CFBundleDisplayName") as? String)
            ?? (bundle.object(forInfoDictionaryKey: "CFBundleName") as? String)
            ?? URL(fileURLWithPath: path).deletingPathExtension().lastPathComponent
        applications.append(TargetApplication(path: bundle.bundlePath, name: name))
    }

    func chooseApplication() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.applicationBundle]
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.directoryURL = URL(fileURLWithPath: "/Applications")
        panel.prompt = "选择应用"
        panel.begin { [weak self] response in
            guard response == .OK, let path = panel.url?.path else { return }
            Task { @MainActor in self?.addApplication(path); self?.selectedApplication = path }
        }
    }

    func refresh() {
        _ = resourceSampler()
        loginItem.refresh()
        guard !serviceRecoveryActive else { return }
        let status = serviceStatus()
        serviceEnabled = status == .enabled
        approvalRequired = status == .requiresApproval
        guard serviceEnabled else {
            awaitingTimeoutConfirmation = false
            client.disconnect()
            state = nil
            diagnosticSnapshot = nil
            return
        }
        guard !readingState else { return }
        readingState = true
        let generation = stateGeneration
        client.state { [weak self] result in
            guard let self else { return }
            self.readingState = false
            // A snapshot requested before a command cannot confirm its outcome.
            guard generation == self.stateGeneration else { self.refresh(); return }
            switch result {
            case .success(let data):
                self.awaitingTimeoutConfirmation = false
                do {
                    let updated = try JSONDecoder().decode(BridgeState.self, from: data)
                    let diagnostic = try DiagnosticSnapshot(data: data)
                    if self.state == nil { self.message = nil }
                    let previous = self.state
                    self.state = updated
                    self.diagnosticSnapshot = diagnostic
                    if let pending = self.pendingSampleExportID, let sample = updated.effectSample,
                       sample.sessionID != pending || !sample.inProgress {
                        self.pendingSampleExportID = nil
                        if sample.sessionID == pending && sample.exportable { self.exportEffectSample() }
                    }
                    if diagnostic.healthAtCapture.inferenceObserved {
                        self.lastActiveDiagnosticSnapshot = diagnostic
                    }
                    if self.routeActive {
                        self.addApplication(updated.application)
                        if self.selectedApplication != updated.application { self.selectedApplication = updated.application }
                        if updated.phase == "running" && !updated.switching {
                            if let route = self.routeToSave, route.application == updated.application,
                               route.outputUID == updated.preferredOutputUID,
                               route.strength == updated.processingStrength,
                               (route.model ?? .light) == (updated.processingModel ?? .light) {
                                self.saveRoute(route)
                                self.routeToSave = nil
                            }
                            if previous?.preferredOutputUID != updated.preferredOutputUID {
                                self.defaults.set(updated.preferredOutputUID, forKey: "selectedOutput")
                            }
                            if previous == nil || previous?.preferredOutputUID != updated.preferredOutputUID || previous?.switching == true {
                                self.selectedOutput = updated.preferredOutputUID
                            }
                        }
                    }
                    if self.outputs.isEmpty || previous?.outputUID != updated.outputUID { self.refreshOutputs() }
                } catch {
                    self.state = nil
                    self.diagnosticSnapshot = nil
                    self.message = "无法读取后台状态"
                }
            case .failure(let error):
                self.state = nil
                self.diagnosticSnapshot = nil
                self.message = "无法连接声音后台，请检查系统的后台运行设置。"
                let canConfirm = error.kind == .timeout && !self.automaticRestartUsed && !self.busy &&
                    !self.audioPermission.isBusy && self.serviceStatus() == .enabled
                let confirmed = canConfirm && self.awaitingTimeoutConfirmation
                self.awaitingTimeoutConfirmation = canConfirm
                // A suspended UI can time out a reply from a healthy backend.
                // Require a fresh query to time out before restarting the service.
                if confirmed {
                    self.changeService(.restart)
                }
            }
        }
    }

    func refreshOutputs() {
        guard serviceEnabled, !readingOutputs, !serviceRecoveryActive else { return }
        readingOutputs = true
        client.outputs { [weak self] result in
            guard let self else { return }
            self.readingOutputs = false
            do {
                let data = try result.get()
                self.outputs = try JSONDecoder().decode([AudioOutput].self, from: data)
                if !self.routeActive && !self.outputs.contains(where: { $0.uid == self.selectedOutput }) {
                    self.selectedOutput = self.outputs.first(where: \.defaultOutput)?.uid ?? self.outputs.first?.uid ?? ""
                }
            } catch { self.message = "无法读取输出设备，请确认扬声器或耳机已连接。" }
        }
    }

    func enableService() {
        guard !audioPermission.isBusy, !busy else { return }
        do { try registerService(); automaticRestartUsed = false; message = nil; refresh() }
        catch { message = "后台服务尚未启用，请在系统设置中允许 Hearlo 运行。"; refresh() }
    }

    func openBackgroundSettings() { SMAppService.openSystemSettingsLoginItems() }

    func setLaunchAtLogin(_ enabled: Bool) {
        guard !busy, !audioPermission.isBusy else { return }
        loginItem.setEnabled(enabled)
    }

    private func beginOperation() {
        awaitingTimeoutConfirmation = false
        stateGeneration &+= 1
        diagnosticSnapshot = nil
        busy = true
    }

    private func finish(_ result: Result<Data, BridgeFailure>, changesRoute: Bool = false, onSuccess: (() -> Void)? = nil) {
        busy = false
        if case .failure = result {
            if changesRoute { routeToSave = nil }
            message = "操作未完成，请检查系统音频权限与所选输出设备。"
        }
        else { onSuccess?(); message = nil }
        refresh()
    }

    private func saveRoute(_ route: SavedRoute) {
        do { try route.save(to: routeURL); settingsMessage = nil }
        catch {
            settingsMessage = route.routingEnabled ? "当前接入正常，但设置未能保存，重启后需要重新接入。" :
                "停止状态未能保存。请检查磁盘空间；后台重启后可能恢复原声转发。"
        }
    }

    private func rememberStop() {
        routeToSave = nil
        // After a confirmed stop, these controls describe the next route.
        let stopped = state?.phase == "stopped"
        let routeState = stopped ? nil : state
        let application = routeState?.application ?? ""
        let outputUID = routeState?.preferredOutputUID ?? ""
        saveRoute(SavedRoute(application: application.isEmpty ? selectedApplication : application,
            outputUID: outputUID.isEmpty ? selectedOutput : outputUID, routingEnabled: false,
            strength: routeState?.processingStrength ?? selectedStrength, model: routeState?.processingModel ?? selectedModel))
        if stopped && settingsMessage == nil { defaults.set(selectedOutput, forKey: "selectedOutput") }
    }

    func start() {
        guard canStart else { return }
        guard audioPermission.hasCompletedRequest else { requestAudioPermission(); return }
        beginOperation()
        routeToSave = SavedRoute(application: URL(fileURLWithPath: selectedApplication).resolvingSymlinksInPath().path,
            outputUID: selectedOutput, routingEnabled: true, strength: selectedStrength, model: selectedModel)
        client.start(application: selectedApplication, output: selectedOutput, enabled: experimentalProcessing,
            strength: selectedStrength.rawValue, model: selectedModel.rawValue) { [weak self] in self?.finish($0, changesRoute: true) }
    }

    func requestAudioPermission() {
        guard canRequestAudioPermission else { return }
        audioPermission.request()
    }

    func toggleProcessing() {
        guard let state, state.phase == "running", !busy, !switching else { return }
        setProcessingEnabled(!state.processingRequested, strength: state.processingStrength)
    }

    private func saveProcessingPreference(enabled: Bool, strength: ProcessingStrength? = nil) {
        experimentalProcessing = enabled
        defaults.set(enabled, forKey: "processingEnabled")
        if let strength {
            selectedStrength = strongOnly ? .strong : strength
            defaults.set(selectedStrength.rawValue, forKey: "processingStrength")
        }
    }

    private func setProcessingEnabled(_ enabled: Bool, strength: ProcessingStrength? = nil) {
        if enabled && strongOnly && strength != .strong {
            setProcessingMode(.strong)
            return
        }
        beginOperation()
        client.setProcessing(enabled) { [weak self] result in
            guard let self else { return }
            self.finish(result) { self.saveProcessingPreference(enabled: enabled, strength: strength) }
        }
    }

    func setProcessingMode(_ mode: ProcessingMode) {
        guard canChangeProcessingMode, processingModes.contains(mode), mode != processingMode else { return }
        guard routeActive, let state else {
            saveProcessingPreference(enabled: mode != .off, strength: mode.strength)
            return
        }
        guard let strength = mode.strength else {
            setProcessingEnabled(false, strength: state.processingStrength)
            return
        }
        beginOperation()
        routeToSave = SavedRoute(application: state.application, outputUID: state.preferredOutputUID,
            routingEnabled: true, strength: strength, model: state.processingModel ?? .light)
        client.setStrength(strength.rawValue) { [weak self] result in
            guard let self else { return }
            self.finish(result, changesRoute: true) { self.saveProcessingPreference(enabled: true, strength: strength) }
        }
    }

    func setModel(_ model: DetectorModel) {
        guard canChangeProcessingMode, model != activeModel, model == .light || supportsQwen else { return }
        guard routeActive, let state else {
            selectedModel = model
            defaults.set(model.rawValue, forKey: "detectorModel")
            return
        }
        beginOperation()
        routeToSave = SavedRoute(application: state.application, outputUID: state.preferredOutputUID,
            routingEnabled: true, strength: state.processingStrength, model: model)
        client.setModel(model.rawValue) { [weak self] result in
            guard let self else { return }
            self.finish(result, changesRoute: true) {
                self.selectedModel = model
                self.defaults.set(model.rawValue, forKey: "detectorModel")
            }
        }
    }

    func retryProcessing() {
        guard let state, state.phase == "running", !busy, !switching else { return }
        setProcessingEnabled(true, strength: state.processingStrength)
    }

    func switchOutput() {
        guard canSwitch else { return }
        beginOperation()
        routeToSave = SavedRoute(application: state?.application ?? selectedApplication, outputUID: selectedOutput,
            routingEnabled: true, strength: state?.processingStrength ?? selectedStrength, model: state?.processingModel ?? selectedModel)
        client.switchOutput(selectedOutput) { [weak self] in self?.finish($0, changesRoute: true) }
    }

    func stop() {
        if serviceRecoveryActive {
            rememberStop()
            if serviceAction != .quit { serviceAction = .stop }
            return
        }
        guard canStop, !busy else { return }
        rememberStop()
        beginOperation()
        client.stop { [weak self] in self?.finish($0) }
    }

    func diagnosticReport(now: Date = Date()) throws -> Data {
        try DiagnosticSnapshot.report(snapshot: diagnosticSnapshot, serviceEnabled: serviceEnabled,
            approvalRequired: approvalRequired, now: now, uiResources: resourceSampler(), lastActiveSnapshot: lastActiveDiagnosticSnapshot)
    }

    func exportDiagnostics() {
        guard !exportingDiagnostics else { return }
        diagnosticsMessage = nil
        do {
            let data = try diagnosticReport()
            let panel = NSSavePanel()
            panel.allowedContentTypes = [.json]
            panel.nameFieldStringValue = "Hearlo-diagnostics.json"
            panel.message = "仅保存版本、运行状态和计数；不含音频、识别文本、应用路径或设备标识。"
            panel.prompt = "保存诊断"
            exportingDiagnostics = true
            panel.begin { [weak self] response in
                let url = response == .OK ? panel.url : nil
                Task { @MainActor in
                    guard let self else { return }
                    self.exportingDiagnostics = false
                    guard let url else { return }
                    do {
                        try data.write(to: url, options: .atomic)
                        self.diagnosticsMessage = "诊断信息已保存到所选位置。"
                    } catch { self.diagnosticsMessage = "诊断信息未能保存，请检查磁盘空间和保存位置。" }
                }
            }
        } catch { diagnosticsMessage = "无法生成诊断信息。" }
    }

    func setEffectSampling(_ enabled: Bool) {
        guard !samplingCommandPending, !exportingSample else { return }
        samplingCommandPending = true
        sampleMessage = nil
        client.setEffectSampling(enabled) { [weak self] result in
            guard let self else { return }
            self.samplingCommandPending = false
            if case .failure(let error) = result {
                self.sampleMessage = error.localizedDescription; self.pendingSampleExportID = nil
            }
            self.refresh()
        }
    }

    func markEffectSample() {
        guard !samplingCommandPending, state?.effectSample?.state == "capturing" else { return }
        samplingCommandPending = true
        client.markEffectSample { [weak self] result in
            guard let self else { return }
            self.samplingCommandPending = false
            if case .failure(let error) = result { self.sampleMessage = error.localizedDescription }
            else { self.sampleMessage = "已标记刚才的问题，再录10秒后自动停止；随后可导出。" }
            self.refresh()
        }
    }

    func stopAndExportEffectSample() {
        guard !samplingCommandPending, let sample = state?.effectSample, sample.recording else { return }
        pendingSampleExportID = sample.sessionID
        setEffectSampling(false)
    }

    func exportEffectSample() {
        guard !exportingSample, state?.effectSample?.exportable == true, let id = state?.effectSample?.sessionID else { return }
        let interrupted = state?.effectSample?.state == "failed"
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.zip]
        panel.nameFieldStringValue = "Hearlo-effect-sample-\(id.prefix(8)).zip"
        panel.message = "包含所选应用的原声、处理后音频及处理明细；仅保存到本机，不上传。"
        panel.prompt = "保存采样包"
        exportingSample = true
        panel.begin { [weak self] response in
            let destination = response == .OK ? panel.url : nil
            Task { @MainActor in
                guard let self else { return }
                guard let destination else { self.exportingSample = false; return }
                do {
                    let diagnostics = try self.diagnosticReport()
                    let note = self.sampleNote
                    try await Task.detached(priority: .utility) {
                        try EffectSampleExport.export(sessionID: id, destination: destination, diagnostics: diagnostics, note: note, interrupted: interrupted)
                    }.value
                    self.sampleMessage = "效果采样包已保存，可将 ZIP 文件交回分析。"
                } catch { self.sampleMessage = "采样包保存失败，请检查磁盘空间；已完成的采样仍保留，可重试。" }
                self.exportingSample = false
            }
        }
    }

    func closeInterface() {
        guard !serviceRecoveryActive else { return }
        audioPermission.cancel()
        client.disconnect()
        terminateApplication()
    }

    func stopAndQuit() {
        if serviceRecoveryActive {
            rememberStop()
            serviceAction = .quit
            return
        }
        guard !busy else { return }
        rememberStop()
        let status = serviceStatus()
        if status == .notRegistered {
            finishFullQuit()
            return
        }
        guard status == .enabled || status == .requiresApproval else {
            message = "无法确认后台服务状态，请检查系统的后台运行设置。"
            return
        }
        beginOperation()
        // Awaiting approval is still registered, but must not be started via XPC.
        if status == .requiresApproval { unregisterAndQuit(); return }
        client.stop { [weak self] _ in
            guard let self else { return }
            // The system can terminate a hung service even when its stop RPC fails.
            self.unregisterAndQuit()
        }
    }

    private func unregisterAndQuit() {
        changeService(.quit)
    }

    private func finishFullQuit() {
        let loginRemoved = loginItem.setEnabled(false)
        refresh()
        if loginRemoved && settingsMessage == nil { closeInterface() }
    }

    func restartService() {
        guard canRestartService, serviceStatus() == .enabled else { return }
        changeService(.restart)
    }

    private func changeService(_ action: ServiceAction) {
        serviceAction = action
        if action == .restart { automaticRestartUsed = true }
        beginOperation()
        state = nil
        message = nil
        client.disconnect()
        Task { @MainActor in
            do {
                // The async completion runs after the old process is killed;
                // only then may the same LaunchAgent be registered again.
                try await unregisterService()
                let requested = serviceAction
                if requested == .restart { try registerService() }
                serviceAction = nil
                busy = false
                if requested == .quit { finishFullQuit() }
                else { refresh() }
            } catch {
                serviceAction = nil
                busy = false
                refresh()
                message = "声音后台未能重新连接或停用，请重试或检查系统的后台运行设置。"
            }
        }
    }
}
