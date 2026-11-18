import Foundation
import ServiceManagement

// IPC and the permission-request boundary are simulated. Tests compile AppModel and
// SavedRoute and write actual settings in a disposable directory/defaults suite.
struct BridgeFailure: Error, Sendable {
    enum Kind: Sendable { case communication, timeout }
    let message: String
    var kind: Kind = .communication
}

@MainActor
final class SystemAudioPermission {
    var isBusy = false
    var hasCompletedRequest = true
    var requests = 0
    func request() { requests += 1; isBusy = true; hasCompletedRequest = false }
    func cancel() { isBusy = false; hasCompletedRequest = false }
}

@MainActor
final class BridgeClient {
    typealias Completion = @MainActor (Result<Data, BridgeFailure>) -> Void
    var states: [Completion] = []
    var commands: [(String, Completion)] = []
    var calls: [String] = []
    var startModels: [String] = []
    var startSettings: [(Bool, String)] = []
    func state(completion: @escaping Completion) { states.append(completion) }
    func outputs(completion: @escaping Completion) {
        completion(.success(Data(#"[{"uid":"preferred","name":"Preferred","default_output":true},{"uid":"backup","name":"Backup","default_output":false}]"#.utf8)))
    }
    func start(application: String, output: String, enabled: Bool, strength: String = "strong", model: String = "light", completion: @escaping Completion) {
        startModels.append(model)
        startSettings.append((enabled, strength))
        calls.append("start"); commands.append(("start", completion))
    }
    func setProcessing(_ enabled: Bool, completion: @escaping Completion) {
        calls.append("processing"); commands.append(("processing", completion))
    }
    func setStrength(_ strength: String, completion: @escaping Completion) {
        calls.append("strength:\(strength)"); commands.append(("strength", completion))
    }
    func setModel(_ model: String, completion: @escaping Completion) {
        calls.append("model:\(model)"); commands.append(("model", completion))
    }
    func stop(completion: @escaping Completion) { calls.append("stop"); commands.append(("stop", completion)) }
    func markEffectSample(completion: @escaping Completion) {
        calls.append("mark"); commands.append(("mark", completion))
    }
    func setEffectSampling(_ enabled: Bool, completion: @escaping Completion) {
        calls.append("sample:\(enabled)"); commands.append(("sample", completion))
    }
    func switchOutput(_ output: String, completion: @escaping Completion) {
        calls.append("switch"); commands.append(("switch", completion))
    }
    func disconnect() {
        let replies = states + commands.map(\.1)
        states.removeAll(); commands.removeAll()
        for reply in replies { reply(.failure(BridgeFailure(message: "disconnected"))) }
    }
    func replyState(_ data: Data) throws {
        try require(!states.isEmpty, "Expected a pending state request")
        states.removeFirst()(.success(data))
    }
    func failState(kind: BridgeFailure.Kind = .communication) throws {
        try require(!states.isEmpty, "Expected a pending state request")
        states.removeFirst()(.failure(BridgeFailure(message: "disconnected", kind: kind)))
    }
    func replyCommand(_ name: String, success: Bool = true) throws {
        try require(commands.first?.0 == name, "Expected command \(name)")
        commands.removeFirst().1(success ? .success(Data()) : .failure(BridgeFailure(message: "test failure")))
    }
}

struct TestFailure: Error { let message: String }
func require(_ value: Bool, _ message: String) throws {
    if !value { throw TestFailure(message: message) }
}

@MainActor
final class Fixture {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    let suite = "com.gravtice.hearlo.tests.\(UUID().uuidString)"
    let defaults: UserDefaults
    let client = BridgeClient()
    var serviceStatus: SMAppService.Status = .enabled
    var unregisterCalls = 0
    var terminateCalls = 0
    var unregisterFails = false
    var registerCalls = 0
    var registerFails = false
    var loginStatus: SMAppService.Status = .notRegistered
    var loginUnregisterCalls = 0
    var loginUnregisterFails = false
    var holdUnregister = false
    var unregisterContinuation: CheckedContinuation<Void, Never>?
    var model: AppModel!
    var url: URL { directory.appendingPathComponent("route.json") }
    let app = "/Applications/Lark.app"

    init(blockWrites: Bool = false, qwenAvailable: Bool = false, savedPreferences: Bool = true) throws {
        defaults = UserDefaults(suiteName: suite)!
        defaults.set(app, forKey: "selectedApplication")
        defaults.set("preferred", forKey: "selectedOutput")
        if savedPreferences {
            defaults.set("light", forKey: "detectorModel")
            defaults.set("gentle", forKey: "processingStrength")
            defaults.set(false, forKey: "processingEnabled")
        }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        if blockWrites { try Data().write(to: url) }
        model = AppModel(client: client, defaults: defaults,
            routeURL: blockWrites ? url.appendingPathComponent("blocked.json") : url,
            serviceStatus: { [unowned self] in self.serviceStatus }, automaticallyRefresh: false,
            loginItem: LoginItem(readStatus: { [unowned self] in self.loginStatus },
                register: { [unowned self] in self.loginStatus = .enabled },
                unregister: { [unowned self] in
                    self.loginUnregisterCalls += 1
                    if self.loginUnregisterFails { throw TestFailure(message: "Login removal failed") }
                    self.loginStatus = .notRegistered
                }),
            qwenAvailable: qwenAvailable,
            unregisterService: { [unowned self] in
                self.unregisterCalls += 1
                if self.holdUnregister {
                    await withCheckedContinuation { self.unregisterContinuation = $0 }
                }
                if self.unregisterFails { throw TestFailure(message: "Unregister failed") }
                self.serviceStatus = .notRegistered
            }, registerService: { [unowned self] in
                self.registerCalls += 1
                if self.registerFails { throw TestFailure(message: "Register failed") }
                self.serviceStatus = .enabled
            }, terminateApplication: { [unowned self] in self.terminateCalls += 1 })
    }
    func clean() {
        defaults.removePersistentDomain(forName: suite)
        try? FileManager.default.removeItem(at: directory)
    }
    func snapshot(_ phase: String, output: String = "preferred", preferred: String = "preferred", switching: Bool = false,
                  application: String? = nil, processing: Bool = true, strength: String = "gentle", detectorModel: String = "light", routeError: String? = nil) throws -> Data {
        try JSONSerialization.data(withJSONObject: ["phase":phase, "error":routeError.map { $0 as Any } ?? NSNull(), "application":application ?? app,
            "output_uid":output, "preferred_output_uid":preferred, "processing_requested":processing, "processing_strength":strength, "processing_model":detectorModel,
            "waiting_for_source":false, "has_audio":true, "recovery":"idle", "switching":switching,
            "notice":NSNull(), "probe":["analysis":["detector":["state":"ready"]]]])
    }
    func update(_ phase: String, output: String = "preferred", preferred: String = "preferred", switching: Bool = false,
                application: String? = nil) throws {
        model.refresh()
        try client.replyState(snapshot(phase, output: output, preferred: preferred, switching: switching, application: application))
    }
    func saved() throws -> SavedRoute { try JSONDecoder().decode(SavedRoute.self, from: Data(contentsOf: url)) }
    func diagnostic() throws -> [String: Any] { try JSONSerialization.jsonObject(with: model.diagnosticReport()) as! [String: Any] }
}

@main @MainActor
struct AppModelTests {
    static func waitForQuitAttempt(_ f: Fixture) async throws {
        let deadline = ContinuousClock.now + .seconds(2)
        while f.model.busy && f.terminateCalls == 0 {
            try require(ContinuousClock.now < deadline, "Quit attempt did not finish")
            try await Task.sleep(for: .milliseconds(1))
        }
    }

    static func main() async throws {
        let tests: [(String, @MainActor () async throws -> Void)] = [
            ("effect_sampling_is_an_explicit_command_without_changing_processing", {
                let f = try Fixture(); defer { f.clean() }
                f.model.setEffectSampling(true)
                try require(f.client.calls == ["sample:true"] && f.model.samplingCommandPending,
                            "Sampling uses its own explicit command")
                f.model.setEffectSampling(true)
                try require(f.client.calls.count == 1, "Prevent duplicate capture commands")
                try f.client.replyCommand("sample")
                try require(!f.model.samplingCommandPending && f.client.startSettings.isEmpty,
                            "Starting a capture never restarts or enables audio processing")
            }),
            ("diagnostic_marker_does_not_change_route_or_processing", {
                let f = try Fixture(); defer { f.clean() }
                f.model.markEffectSample()
                try require(f.client.calls.isEmpty, "No recording means no marker command")
                var state = try JSONSerialization.jsonObject(with: f.snapshot("running")) as! [String: Any]
                state["effect_sample"] = ["state": "capturing", "session_id": UUID().uuidString, "frames": 48000, "retained_segments": 2]
                f.model.refresh()
                try f.client.replyState(JSONSerialization.data(withJSONObject: state))
                f.client.calls.removeAll()
                f.model.markEffectSample()
                try require(f.client.calls == ["mark"] && f.model.samplingCommandPending, "Marker uses a separate control command")
                f.model.markEffectSample()
                try require(f.client.calls == ["mark"], "Double-click cannot send duplicate pending markers")
                try f.client.replyCommand("mark")
                try require(!f.model.samplingCommandPending && f.client.startSettings.isEmpty, "Marker preserves route")
            }),
            ("idle_playback_keeps_route_and_neutral_status", {
                let f = try Fixture(); defer { f.clean() }
                var idle = try JSONSerialization.jsonObject(with: f.snapshot("running")) as! [String: Any]
                idle["waiting_for_source"] = true; idle["has_audio"] = false; idle["probe_age_us"] = 10000
                idle["probe"] = ["event":"progress", "nonzero_input_frames":48000,
                    "source_activity":["state":"idle", "observation_age_us":10000, "playing_processes":0],
                    "analysis":["detector":["state":"ready"]]]
                f.model.refresh(); try f.client.replyState(JSONSerialization.data(withJSONObject:idle))
                try require(f.model.statusText == "等待应用声音" && f.model.routeActive && !f.model.canStart &&
                    f.model.canStop && f.model.routeFailureMessage == nil && f.model.processingHealth?.code == "source_idle" &&
                    f.model.processingHealth?.attention == false && f.client.calls.isEmpty,
                    "Idle should show normal waiting, preserve manual stop and avoid reconnect commands")
                try f.update("running")
                try require(f.model.statusText == "英文实验处理已开启" && f.client.calls.isEmpty,
                    "Fresh playback automatically restores the existing active display")
            }),
            ("delayed_bridge_reply_does_not_certify_idle", {
                let f = try Fixture(); defer { f.clean() }
                var idle = try JSONSerialization.jsonObject(with: f.snapshot("running")) as! [String: Any]
                idle["has_audio"] = false
                idle["waiting_for_source"] = true
                idle["snapshot_continuous_us"] = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) / 1000 - 109000
                idle["probe_age_us"] = 60000
                idle["probe"] = ["event":"progress", "source_activity":["state":"idle",
                    "observation_age_us":300000, "playing_processes":0]]
                f.model.refresh(); try f.client.replyState(JSONSerialization.data(withJSONObject:idle))
                try require(f.model.processingHealth?.code == "no_audio" && f.model.routeActive,
                    "Age the observation across delivery to the main actor without stopping the route")
                let report = String(decoding: try f.model.diagnosticReport(), as: UTF8.self)
                try require(!report.contains("snapshot_continuous_us"), "The internal uptime stamp is not exported")
                try require((try f.diagnostic()["snapshot_age_seconds"] as? Double ?? 0) >= 0.109,
                    "Exported snapshot age includes delivery time")
            }),
            ("selfcheck_preserves_active_evidence_separately_from_later_route_failure", {
                let f = try Fixture(qwenAvailable: true); defer { f.clean() }
                var active = try JSONSerialization.jsonObject(with: f.snapshot("running", strength: "strong", detectorModel: "qwen-metal")) as! [String: Any]
                active["probe_age_us"] = 10000
                active["probe"] = ["event":"progress", "nonzero_input_frames":48000,
                    "playback":["device_sample_rate":48000,"dsp_sample_rate":48000,
                        "applied_gain":["revision":3,"frames":48000,"signal_frames":40000,"deep_frames":4800]],
                    "analysis":["detector":["state":"ready","applied_model":"qwen-metal","applied_strength":"strong","applied_control_revision":3,
                        "request_timing":["model":"qwen-metal","backend":"ggml-metal-f32","configuration":["revision":3,"succeeded":50]]]]]
                f.model.refresh()
                try f.client.replyState(JSONSerialization.data(withJSONObject: active))
                try require(f.model.processingHealth?.code == "attenuation_observed", "Expose the current actual effect")
                f.model.refresh()
                try f.client.replyState(f.snapshot("failed", routeError: "Unsupported audio sample rate: 24000.000000"))
                let report = try f.diagnostic()
                let old = report["last_active_snapshot"] as! [String: Any]
                let oldState = old["state"] as! [String: Any]
                try require(f.model.processingHealth?.code == "route_failed" &&
                    old["is_current"] as? Bool == false && oldState["processing_model"] as? String == "qwen-metal" &&
                    oldState["processing_strength"] as? String == "strong", "Keep last running configuration, never replace current failure")
                f.model.refresh(); try f.client.failState()
                let disconnected = try f.diagnostic()
                try require(f.model.processingHealth == nil && disconnected["state"] == nil &&
                    disconnected["last_active_snapshot"] != nil, "A disconnect retains explicitly historical evidence only")
                try require(f.client.calls.isEmpty, "Selfcheck must not change routing, strength, or start capture")
            }),
            ("model_choice_is_saved_after_bridge_confirmation", {
                let f = try Fixture(qwenAvailable: true); defer { f.clean() }
                try f.update("running")
                f.model.setModel(.qwen)
                try require(f.client.calls.last == "model:qwen-metal" && f.model.activeModel == .light,
                    "Send a model request without pretending it is applied")
                try f.client.replyCommand("model")
                try f.client.replyState(f.snapshot("running", detectorModel: "qwen-metal"))
                try require(f.model.activeModel == .qwen && f.saved().model == .qwen,
                    "Confirmed model selection persists independently of strength")
                f.model.setProcessingMode(.off)
                try require(f.client.calls.last == "processing", "Pause is still independent from model selection")
            }),
            ("paused_model_choice_reaches_next_start", {
                let f = try Fixture(qwenAvailable: true); defer { f.clean() }
                try f.update("stopped")
                f.model.setModel(.qwen)
                try require(f.client.calls.isEmpty && f.model.processingMode == .off,
                    "Choosing a model never starts audio or processing")
                f.model.start()
                try require(f.client.startModels == ["qwen-metal"] && f.client.startSettings.first?.0 == false,
                    "Start uses selected model and preserves paused processing")
            }),
            ("full_quit_removes_login_after_background", {
                let f = try Fixture(); defer { f.clean() }
                f.loginStatus = .enabled
                try f.update("running"); f.model.stopAndQuit()
                try require(f.loginUnregisterCalls == 0, "Stop audio before removing automatic startup")
                try f.client.replyCommand("stop"); try await waitForQuitAttempt(f)
                try require(f.unregisterCalls == 1 && f.loginUnregisterCalls == 1 && f.terminateCalls == 1,
                    "Complete quit removes both registrations before terminating")
            }),
            ("full_quit_login_failure_stops_audio_and_stays_open", {
                let f = try Fixture(); defer { f.clean() }
                f.loginStatus = .enabled; f.loginUnregisterFails = true
                try f.update("running"); f.model.stopAndQuit()
                try f.client.replyCommand("stop"); try await waitForQuitAttempt(f)
                try require(f.serviceStatus == .notRegistered && f.terminateCalls == 0 && f.model.loginItem.message != nil,
                    "Login failure must not prevent background shutdown or claim complete quit")
                f.loginUnregisterFails = false; f.model.stopAndQuit()
                try require(f.loginUnregisterCalls == 2 && f.terminateCalls == 1 && f.client.calls == ["stop"],
                    "Explicit retry removes login without reconnecting the stopped backend")
            }),
            ("close_interface_preserves_login_choice", {
                let f = try Fixture(); defer { f.clean() }
                f.loginStatus = .enabled; f.model.closeInterface()
                try require(f.loginUnregisterCalls == 0 && f.unregisterCalls == 0 && f.terminateCalls == 1,
                    "Closing the UI keeps the selected login and background behavior")
            }),
            ("login_toggle_does_not_start_audio_or_background", {
                let f = try Fixture(); defer { f.clean() }
                f.serviceStatus = .notRegistered; f.model.setLaunchAtLogin(true)
                try require(f.loginStatus == .enabled && f.registerCalls == 0 && f.client.calls.isEmpty &&
                    f.model.audioPermission.requests == 0 && !FileManager.default.fileExists(atPath: f.url.path),
                    "Login preference cannot authorize recording or implicitly register the audio backend")
                f.model.stopAndQuit()
                try require(f.loginUnregisterCalls == 1 && f.terminateCalls == 1,
                    "Login-only setup can also be fully quit")
            }),
            ("fresh_defaults_reach_explicit_start", {
                let f = try Fixture(qwenAvailable: true, savedPreferences: false); defer { f.clean() }
                try require(f.model.selectedModel == .qwen && f.model.processingMode == .mute,
                    "Fresh settings select Qwen and mute")
                try require(f.client.calls.isEmpty && !FileManager.default.fileExists(atPath: f.url.path),
                    "Default selection does not start audio or save an active route")
                try f.update("stopped")
                try require(f.model.processingMode == .mute && f.model.activeModel == .qwen,
                    "Idle bridge defaults do not replace the next route selection")
                f.model.start()
                try require(f.client.startModels == ["qwen-metal"] && f.client.startSettings.count == 1 &&
                    f.client.startSettings[0].0 && f.client.startSettings[0].1 == "mute",
                    "Explicit start sends Qwen and enabled mute together")
                try f.client.replyCommand("start")
                try f.client.replyState(f.snapshot("running", strength: "mute", detectorModel: "qwen-metal"))
                try require(try f.saved().strength == .mute && f.saved().model == .qwen,
                    "Confirmed defaults are persisted in the actual route")
            }),
            ("fresh_defaults_without_qwen_keep_available_model", {
                let f = try Fixture(savedPreferences: false); defer { f.clean() }
                try require(!f.model.supportsQwen && f.model.activeModel == .light && f.model.processingMode == .mute,
                    "A build without Qwen resources cannot select an unavailable model")
            }),
            ("build25_processing_preferences_migrate_off", {
                let f = try Fixture(qwenAvailable: true); defer { f.clean() }
                f.defaults.removeObject(forKey: "processingEnabled")
                f.defaults.set("qwen-metal", forKey: "detectorModel")
                f.defaults.set("strong", forKey: "processingStrength")
                let client = BridgeClient()
                let model = AppModel(client: client, defaults: f.defaults, routeURL: f.url,
                    serviceStatus: { .enabled }, automaticallyRefresh: false, qwenAvailable: true)
                model.refresh(); try client.replyState(f.snapshot("stopped"))
                try require(model.processingMode == .off && model.selectedStrength == .strong,
                    "Legacy settings retain strong depth and the old default off")
                model.start()
                try require(client.startModels == ["qwen-metal"] && client.startSettings.count == 1 &&
                    !client.startSettings[0].0 && client.startSettings[0].1 == "strong",
                    "Starting after upgrade must preserve legacy bypass")
                try require(f.defaults.object(forKey: "processingEnabled") as? Bool == false,
                    "Persist the migration result")
            }),
            ("fresh_model_only_change_preserves_enabled_default", {
                let f = try Fixture(qwenAvailable: true, savedPreferences: false); defer { f.clean() }
                f.model.setModel(.light)
                let client = BridgeClient()
                let reopened = AppModel(client: client, defaults: f.defaults, routeURL: f.url,
                    serviceStatus: { .enabled }, automaticallyRefresh: false, qwenAvailable: true)
                reopened.refresh(); try client.replyState(f.snapshot("stopped"))
                reopened.start()
                try require(client.startModels == ["light"] && client.startSettings.count == 1 &&
                    client.startSettings[0].0 && client.startSettings[0].1 == "mute",
                    "Saving only the model must retain the processing default on relaunch")
            }),
            ("raw10_defaults_and_controls_use_only_supported_strength", {
                let f = try Fixture(savedPreferences: false); defer { f.clean() }
                let client = BridgeClient()
                let model = AppModel(client: client, defaults: f.defaults, routeURL: f.url,
                    serviceStatus: { .enabled }, automaticallyRefresh: false, qwenAvailable: false, modelKind: "raw10")
                model.refresh(); try client.replyState(f.snapshot("stopped"))
                try require(model.processingModes == [.off, .strong] && model.processingMode == .strong,
                    "Raw10 exposes only valid processing choices")
                model.setProcessingMode(.mute)
                model.start()
                try require(client.startModels == ["light"] && client.startSettings.count == 1 &&
                    client.startSettings[0].0 && client.startSettings[0].1 == "strong",
                    "Raw10 first start uses an enabled strength accepted by Bridge")
            }),
            ("automatic_bypass_preserves_user_preference", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("running")
                f.model.setProcessingMode(.strong)
                try f.client.replyCommand("strength")
                try f.client.replyState(f.snapshot("running", strength: "strong"))
                f.model.refresh()
                try f.client.replyState(f.snapshot("running", processing: false, strength: "strong"))
                try require(f.model.processingMode == .off && f.defaults.bool(forKey: "processingEnabled"),
                    "The UI reflects backend bypass without saving it")
                let reopened = AppModel(client: BridgeClient(), defaults: f.defaults, routeURL: f.url,
                    serviceStatus: { .notRegistered }, automaticallyRefresh: false)
                try require(reopened.processingMode == .strong, "Reopen with the last accepted user choice")
            }),
            ("idle_choices_override_new_defaults_on_relaunch", {
                let f = try Fixture(qwenAvailable: true, savedPreferences: false); defer { f.clean() }
                f.model.setModel(.light)
                f.model.setProcessingMode(.gentle)
                f.model.setProcessingMode(.off)
                let client = BridgeClient()
                let reopened = AppModel(client: client, defaults: f.defaults, routeURL: f.url,
                    serviceStatus: { .notRegistered }, automaticallyRefresh: false, qwenAvailable: true)
                try require(reopened.activeModel == .light && reopened.selectedStrength == .gentle &&
                    reopened.processingMode == .off && f.client.calls.isEmpty && client.calls.isEmpty,
                    "Saved light/gentle/off choices survive relaunch without opening audio")
            }),
            ("saved_strength_off_and_explicit_start", {
                let f = try Fixture(); defer { f.clean() }
                try require(f.model.processingMode == .off && f.model.selectedStrength == .gentle,
                    "An explicit saved off/gentle choice overrides the new default")
                try f.update("stopped")
                f.model.setProcessingMode(.strong)
                try require(f.client.calls.isEmpty && f.model.processingMode == .strong, "An idle choice does not open audio")
                f.model.start()
                try require(f.client.startSettings.count == 1 && f.client.startSettings[0].0 &&
                    f.client.startSettings[0].1 == "strong", "Start sends enabled and depth together")
            }),
            ("strength_saved_only_after_confirmation", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("running")
                f.model.setProcessingMode(.strong)
                try require(f.client.calls == ["strength:strong"] && f.model.busy && f.model.processingMode == .gentle,
                    "Keep the confirmed depth while its change is pending")
                try f.client.replyCommand("strength")
                try f.client.replyState(f.snapshot("running"))
                try require(!FileManager.default.fileExists(atPath: f.url.path), "An old depth cannot confirm the change")
                f.model.refresh(); try f.client.replyState(f.snapshot("running", strength: "strong"))
                try require(try f.saved().strength == .strong && f.model.processingMode == .strong &&
                    f.defaults.string(forKey: "processingStrength") == "strong", "Save the accepted depth and UI preference")
            }),
            ("mute_selection_requires_confirmed_state_and_can_return_to_strong", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("running")
                f.model.setProcessingMode(.mute)
                try require(f.client.calls == ["strength:mute"] && f.model.processingMode == .gentle,
                    "Mute uses the existing live control without claiming success early")
                try f.client.replyCommand("strength")
                try f.client.replyState(f.snapshot("running", strength: "mute"))
                let savedMute = try f.saved()
                try require(f.model.processingMode == .mute && f.model.selectedStrength == .mute &&
                    f.model.processingMode.title == "静音" && savedMute.strength == .mute,
                    "Confirmed mute persists and is displayed as a separate choice")
                f.model.setProcessingMode(.strong)
                try f.client.replyCommand("strength")
                try f.client.replyState(f.snapshot("running", strength: "strong"))
                let savedStrong = try f.saved()
                try require(f.model.processingMode == .strong && savedStrong.strength == .strong,
                    "A user can return from mute to normal attenuation")
            }),
            ("strength_failure_keeps_confirmed_depth", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("running"); f.model.setProcessingMode(.strong)
                try f.client.replyCommand("strength", success: false)
                try f.client.replyState(f.snapshot("running"))
                try require(f.model.processingMode == .gentle && f.model.message != nil &&
                    !FileManager.default.fileExists(atPath: f.url.path), "Do not save or display an unaccepted strength")
            }),
            ("strength_off_and_restore_do_not_resume", {
                let f = try Fixture(); defer { f.clean() }
                f.model.refresh(); try f.client.replyState(f.snapshot("running", strength: "strong"))
                f.model.setProcessingMode(.off); try f.client.replyCommand("processing")
                try f.client.replyState(f.snapshot("running", processing: false, strength: "strong"))
                try require(f.model.processingMode == .off && f.model.selectedStrength == .strong,
                    "Off retains depth without indicating active processing")
                f.model.refresh(); try f.client.replyState(f.snapshot("running", processing: false, strength: "strong"))
                try require(f.client.calls == ["processing"], "A restored snapshot does not send a resume")
                let restarted = AppModel(client: BridgeClient(), defaults: f.defaults, routeURL: f.url,
                    serviceStatus: { .notRegistered }, automaticallyRefresh: false)
                try require(restarted.processingMode == .off && restarted.selectedStrength == .strong,
                    "Relaunch remembers depth but keeps experimental processing off")
            }),
            ("strength_change_blocked_during_handoff", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("running", switching: true); f.model.setProcessingMode(.strong)
                try require(f.client.calls.isEmpty, "Strength cannot compete with an output handoff")
            }),
            ("idle_full_quit_preserves_selected_route", {
                let f = try Fixture(); defer { f.clean() }
                try SavedRoute(application: f.app, outputUID: "preferred", routingEnabled: true, strength: .gentle, model: .light).save(to: f.url)
                try f.update("stopped", output: "", preferred: "", application: "")
                f.model.stopAndQuit()
                try require(try f.saved() == SavedRoute(application: f.app, outputUID: "preferred", routingEnabled: false, strength: .gentle, model: .light),
                    "An empty idle backend must not erase the selected route when saving stop")
                try require(f.client.calls == ["stop"] && f.unregisterCalls == 0, "Persist stop before waiting for shutdown")
                try f.client.replyCommand("stop"); try await waitForQuitAttempt(f)
                try require(f.unregisterCalls == 1 && f.terminateCalls == 1, "Preserving route must not prevent complete quit")
            }),
            ("stop_empty_application_keeps_selected_application", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("failed", output: "backup", preferred: "confirmed-preference", application: "")
                f.model.stop()
                try require(try f.saved() == SavedRoute(application: f.app, outputUID: "confirmed-preference", routingEnabled: false, strength: .gentle, model: .light),
                    "Only the empty application should fall back to the UI selection")
            }),
            ("stopped_selection_survives_full_quit_and_relaunch", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("running", output: "backup")
                f.model.stop(); try f.client.replyCommand("stop")
                try f.client.replyState(f.snapshot("stopped", output: "backup"))
                f.model.selectedApplication = "/Applications/zoom.us.app"
                f.model.selectedOutput = "backup"
                f.model.setProcessingMode(.strong)
                try f.update("stopped", output: "backup")
                try require(f.model.selectedApplication == "/Applications/zoom.us.app" && f.model.selectedOutput == "backup",
                    "Polling the previous stopped route must not change the next selection")
                f.model.stopAndQuit()
                try require(try f.saved() == SavedRoute(application: "/Applications/zoom.us.app", outputUID: "backup",
                    routingEnabled: false, strength: .strong, model: .light), "A stopped route must save the user's next selection before shutdown")
                try require(f.client.calls == ["stop", "stop"], "Choosing a stopped route must not start audio or processing")
                try f.client.replyCommand("stop"); try await waitForQuitAttempt(f)
                let client = BridgeClient()
                let reopened = AppModel(client: client, defaults: f.defaults, routeURL: f.url,
                    serviceStatus: { .notRegistered }, automaticallyRefresh: false)
                try require(reopened.selectedApplication == "/Applications/zoom.us.app" && reopened.selectedOutput == "backup" &&
                    reopened.selectedStrength == .strong && reopened.processingMode == .strong && client.calls.isEmpty,
                    "Relaunch remembers the next processing selection without starting audio")
                try require(f.unregisterCalls == 1 && f.terminateCalls == 1, "Complete quit still unregisters and exits")
            }),
            ("stopped_output_choice_updates_relaunch_preference", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("stopped")
                f.model.selectedOutput = "backup"
                f.model.stopAndQuit()
                try require(try f.saved().outputUID == "backup" && f.defaults.string(forKey: "selectedOutput") == "backup",
                    "A stopped output choice must agree in route settings and the next UI launch")
            }),
            ("stopped_selection_disk_error_keeps_quit_visible", {
                let f = try Fixture(blockWrites: true); defer { f.clean() }
                try f.update("stopped")
                f.model.selectedOutput = "backup"
                f.model.stopAndQuit()
                try f.client.replyCommand("stop"); try await waitForQuitAttempt(f)
                try require(f.model.settingsMessage != nil && f.unregisterCalls == 1 && f.terminateCalls == 0,
                    "A failed stop record still disables the service but keeps the warning visible")
                try require(f.defaults.string(forKey: "selectedOutput") == "preferred",
                    "Do not claim the new output was persisted when the stop record could not be written")
            }),
            ("stop_empty_preference_keeps_selected_output", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("failed", output: "backup", preferred: "", application: "/Applications/Confirmed.app")
                f.model.stop()
                try require(try f.saved() == SavedRoute(application: "/Applications/Confirmed.app", outputUID: "preferred", routingEnabled: false, strength: .gentle, model: .light),
                    "An empty preference must retain the selected output, not the temporary actual output")
            }),
            ("stop_confirmed_route_wins_over_unapplied_selection", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("running", output: "backup")
                f.model.selectedApplication = "/Applications/Unapplied.app"
                f.model.selectedOutput = "unapplied-output"
                f.model.stop()
                try require(try f.saved() == SavedRoute(application: f.app, outputUID: "preferred", routingEnabled: false, strength: .gentle, model: .light),
                    "Confirmed nonempty route fields must survive pending UI selections and automatic fallback")
            }),
            ("quit_before_route_selection_still_saves_stop", {
                let f = try Fixture(); defer { f.clean() }
                f.model.selectedApplication = ""; f.model.selectedOutput = ""
                f.serviceStatus = .notRegistered; f.model.refresh(); f.model.stopAndQuit()
                try require(try f.saved() == SavedRoute(application: "", outputUID: "", routingEnabled: false, strength: .gentle, model: .light),
                    "A user who has not chosen a route must still be able to disable restoration")
                try require(f.terminateCalls == 1 && f.client.calls.isEmpty, "No route selection or IPC is required to quit")
            }),
            ("full_quit_unregisters_pending_approval", {
                let f = try Fixture(); defer { f.clean() }
                f.serviceStatus = .requiresApproval; f.model.refresh()
                f.model.stopAndQuit(); f.model.stopAndQuit()
                await Task.yield()
                try await waitForQuitAttempt(f)
                try require(f.unregisterCalls == 1 && f.terminateCalls == 1,
                    "Pending registration must be removed exactly once before quitting")
                try require(f.client.calls.isEmpty && f.client.states.isEmpty,
                    "A service awaiting approval must not be started through XPC")
                try require(try !f.saved().routingEnabled, "Quit must persist the disabled route")
            }),
            ("full_quit_pending_unregister_failure_stays_open", {
                let f = try Fixture(); defer { f.clean() }
                f.serviceStatus = .requiresApproval; f.unregisterFails = true; f.model.refresh()
                f.model.stopAndQuit()
                await Task.yield()
                try await waitForQuitAttempt(f)
                try require(f.unregisterCalls == 1 && f.terminateCalls == 0 && !f.model.busy,
                    "Failed unregistration must keep the UI available for recovery")
                try require(f.model.message != nil && f.client.calls.isEmpty, "Show failure without launching the service")
            }),
            ("full_quit_stops_enabled_route_before_unregistering", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("running")
                f.model.stopAndQuit(); f.model.stopAndQuit()
                try require(f.client.calls == ["stop"] && f.unregisterCalls == 0 && f.terminateCalls == 0,
                    "Unregistration and termination must wait for the route stop reply")
                try require(try !f.saved().routingEnabled, "Save stop before sending the command")
                try f.client.replyCommand("stop")
                try await waitForQuitAttempt(f)
                try require(f.unregisterCalls == 1 && f.terminateCalls == 1, "Confirmed stop permits unregister then quit")
            }),
            ("full_quit_stop_failure_still_unregisters", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("running"); f.model.stopAndQuit()
                try f.client.replyCommand("stop", success: false)
                try await waitForQuitAttempt(f)
                try require(f.unregisterCalls == 1 && f.terminateCalls == 1,
                    "Explicit full quit must not depend on a hung service acknowledging stop")
                try require(try !f.saved().routingEnabled, "Stop intent remains saved on IPC failure")
            }),
            ("confirmed_timeouts_restart_once_without_start_or_processing_command", {
                let f = try Fixture(); defer { f.clean() }
                try SavedRoute(application: f.app, outputUID: "preferred", routingEnabled: true).save(to: f.url)
                try f.update("running"); f.model.refresh(); try f.client.failState(kind: .timeout)
                await Task.yield()
                try require(f.unregisterCalls == 0 && !f.model.serviceRecoveryActive, "One timeout requires a fresh query before restart")
                f.model.refresh(); try f.client.failState(kind: .timeout)
                try await waitForQuitAttempt(f)
                try require(f.unregisterCalls == 1 && f.registerCalls == 1 && f.client.calls.isEmpty,
                    "One service restart uses saved original-only restoration, not an explicit processing command")
                try require(try f.saved().routingEnabled, "Automatic recovery must retain the intended route")
                try f.client.failState(kind: .timeout)
                await Task.yield()
                try require(f.unregisterCalls == 1 && f.registerCalls == 1 && f.model.canRestartService,
                    "A second timeout cannot start a restart loop; manual recovery remains available")
                f.model.restartService(); try await waitForQuitAttempt(f)
                try require(f.unregisterCalls == 2 && f.registerCalls == 2, "Explicit recovery permits one more attempt")
            }),
            ("healthy_reply_clears_timeout_confirmation", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("running"); f.model.refresh(); try f.client.failState(kind: .timeout)
                await Task.yield()
                try require(f.unregisterCalls == 0 && !f.model.busy, "First timeout cannot prove the backend is hung")
                try f.update("running")
                f.model.refresh(); try f.client.failState(kind: .timeout)
                await Task.yield()
                try require(f.unregisterCalls == 0, "A successful state reply breaks consecutive timeouts")
            }),
            ("ordinary_error_clears_timeout_confirmation", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("running"); f.model.refresh(); try f.client.failState(kind: .timeout)
                f.model.refresh(); try f.client.failState()
                f.model.refresh(); try f.client.failState(kind: .timeout)
                await Task.yield()
                try require(f.unregisterCalls == 0, "Different connection failures do not confirm two consecutive timeouts")
            }),
            ("malformed_reply_clears_timeout_confirmation", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("running"); f.model.refresh(); try f.client.failState(kind: .timeout)
                f.model.refresh(); try f.client.replyState(Data("invalid".utf8))
                f.model.refresh(); try f.client.failState(kind: .timeout)
                await Task.yield()
                try require(f.unregisterCalls == 0, "A malformed reply still proves the backend responded")
            }),
            ("user_command_clears_timeout_confirmation", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("running"); f.model.refresh(); try f.client.failState(kind: .timeout)
                f.model.stop(); try f.client.replyCommand("stop")
                try f.client.failState(kind: .timeout)
                await Task.yield()
                try require(f.unregisterCalls == 0, "A user command breaks the earlier automatic recovery decision")
            }),
            ("service_disabled_clears_timeout_confirmation", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("running"); f.model.refresh(); try f.client.failState(kind: .timeout)
                f.serviceStatus = .notRegistered; f.model.refresh()
                f.serviceStatus = .enabled; f.model.refresh(); try f.client.failState(kind: .timeout)
                await Task.yield()
                try require(f.unregisterCalls == 0, "A new service lifecycle needs fresh timeout confirmation")
            }),
            ("ordinary_disconnect_does_not_restart", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("running"); f.model.refresh(); try f.client.failState()
                await Task.yield()
                try require(f.unregisterCalls == 0 && !f.model.busy, "Interruption may be normal service restart")
            }),
            ("timeout_during_stop_does_not_restart", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("running"); f.model.stop(); f.model.refresh(); try f.client.failState(kind: .timeout)
                f.model.refresh(); try f.client.failState(kind: .timeout)
                try require(f.unregisterCalls == 0 && f.model.busy, "User command owns recovery while pending")
                try f.client.replyCommand("stop")
            }),
            ("timeout_after_background_revocation_does_not_restart", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("running"); f.model.refresh(); try f.client.failState(kind: .timeout)
                f.model.refresh(); f.serviceStatus = .requiresApproval
                try f.client.failState(kind: .timeout)
                await Task.yield()
                try require(f.unregisterCalls == 0 && f.registerCalls == 0, "Do not re-register revoked background access")
            }),
            ("timeout_while_permission_request_does_not_restart", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("stopped"); f.model.refresh(); try f.client.failState(kind: .timeout)
                f.model.audioPermission.isBusy = true
                f.model.refresh(); try f.client.failState(kind: .timeout)
                await Task.yield()
                try require(f.unregisterCalls == 0, "Keep permission request ownership intact")
            }),
            ("stop_overrides_pending_restart", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("running"); f.holdUnregister = true
                f.model.refresh(); try f.client.failState(kind: .timeout)
                await Task.yield()
                try require(f.unregisterCalls == 0 && !f.model.serviceRecoveryActive, "One timeout requires a fresh query before restart")
                f.model.refresh(); try f.client.failState(kind: .timeout)
                while f.unregisterContinuation == nil { await Task.yield() }
                try require(f.registerCalls == 0 && f.model.serviceRecoveryActive && f.model.canStop,
                    "Do not register before system removal completes; keep stop available")
                f.model.refresh(); f.model.refreshOutputs(); f.model.closeInterface()
                try require(f.client.states.isEmpty && f.terminateCalls == 0, "No reconnect or premature UI exit during removal")
                f.model.stop(); try require(try !f.saved().routingEnabled, "Stop intent must be saved before removal completes")
                f.unregisterContinuation?.resume(); try await waitForQuitAttempt(f)
                try require(f.registerCalls == 0 && f.terminateCalls == 0 && !f.model.serviceEnabled,
                    "User stop cancels automatic re-registration")
            }),
            ("full_quit_overrides_pending_restart", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("running"); f.holdUnregister = true
                f.model.refresh(); try f.client.failState(kind: .timeout)
                await Task.yield()
                try require(f.unregisterCalls == 0 && !f.model.serviceRecoveryActive, "One timeout requires a fresh query before restart")
                f.model.refresh(); try f.client.failState(kind: .timeout)
                while f.unregisterContinuation == nil { await Task.yield() }
                f.model.stopAndQuit(); f.model.stop()
                try require(try !f.saved().routingEnabled, "Quit stop marker persists immediately")
                f.unregisterContinuation?.resume(); try await waitForQuitAttempt(f)
                try require(f.registerCalls == 0 && f.terminateCalls == 1, "Stop cannot downgrade pending full quit")
            }),
            ("restart_unregister_failure_does_not_register_or_loop", {
                let f = try Fixture(); defer { f.clean() }
                f.unregisterFails = true
                try f.update("running"); f.model.refresh(); try f.client.failState(kind: .timeout)
                await Task.yield()
                try require(f.unregisterCalls == 0 && !f.model.serviceRecoveryActive, "One timeout requires a fresh query before restart")
                f.model.refresh(); try f.client.failState(kind: .timeout)
                try await waitForQuitAttempt(f)
                try require(f.registerCalls == 0 && f.model.message != nil, "Failed removal prevents duplicate service startup")
                try f.client.failState(kind: .timeout); await Task.yield()
                try require(f.unregisterCalls == 1, "Removal failure cannot trigger a retry loop")
            }),
            ("restart_register_failure_leaves_service_disabled", {
                let f = try Fixture(); defer { f.clean() }
                f.registerFails = true
                try f.update("running"); f.model.refresh(); try f.client.failState(kind: .timeout)
                await Task.yield()
                try require(f.unregisterCalls == 0 && !f.model.serviceRecoveryActive, "One timeout requires a fresh query before restart")
                f.model.refresh(); try f.client.failState(kind: .timeout)
                try await waitForQuitAttempt(f)
                try require(f.unregisterCalls == 1 && f.registerCalls == 1 && !f.model.serviceEnabled && f.model.message != nil,
                    "A failed registration is visible and does not hide an inactive service")
            }),
            ("full_quit_unregistered_skips_service_calls", {
                let f = try Fixture(); defer { f.clean() }
                f.serviceStatus = .notRegistered; f.model.refresh(); f.model.stopAndQuit()
                try require(f.unregisterCalls == 0 && f.terminateCalls == 1 && f.client.calls.isEmpty,
                    "An unregistered service needs no IPC or unregistration")
            }),
            ("full_quit_missing_service_keeps_failure_visible", {
                let f = try Fixture(); defer { f.clean() }
                f.serviceStatus = .notFound; f.model.refresh(); f.model.stopAndQuit()
                try require(f.terminateCalls == 0 && f.unregisterCalls == 0 && f.client.calls.isEmpty,
                    "An unavailable service status must not be treated as successful removal")
                try require(f.model.message != nil && !f.model.busy, "Keep the recovery message visible")
            }),
            ("full_quit_reads_current_service_status", {
                let f = try Fixture(); defer { f.clean() }
                f.serviceStatus = .notRegistered; f.model.refresh()
                f.serviceStatus = .enabled
                f.model.stopAndQuit()
                try require(f.client.calls == ["stop"] && f.terminateCalls == 0,
                    "A stale disabled display cannot skip stopping a now-enabled service")
                try f.client.replyCommand("stop"); try await waitForQuitAttempt(f)
                try require(f.unregisterCalls == 1 && f.terminateCalls == 1, "Fresh service status controls shutdown")
            }),
            ("full_quit_revoked_service_does_not_connect", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("running")
                f.serviceStatus = .requiresApproval
                f.model.stopAndQuit()
                await Task.yield()
                try await waitForQuitAttempt(f)
                try require(f.client.calls.isEmpty && f.unregisterCalls == 1 && f.terminateCalls == 1,
                    "Revoked approval must remove registration without another XPC request")
            }),
            ("full_quit_disk_error_still_unregisters_pending_service", {
                let f = try Fixture(blockWrites: true); defer { f.clean() }
                f.serviceStatus = .requiresApproval; f.model.refresh(); f.model.stopAndQuit()
                await Task.yield()
                try await waitForQuitAttempt(f)
                try require(f.unregisterCalls == 1 && f.terminateCalls == 0 && !f.model.busy,
                    "Failed persistence must not prevent unregistration or hide its warning")
                try require(f.model.settingsMessage != nil && !f.model.serviceEnabled, "Keep the save warning visible")
            }),
            ("ui_resources_are_observed_without_background_or_audio", {
                let f = try Fixture(); defer { f.clean() }
                var samples = 0
                let model = AppModel(client: f.client, defaults: f.defaults, routeURL: f.url,
                    serviceStatus: { .notRegistered }, automaticallyRefresh: false, resourceSampler: {
                        samples += 1
                        return ["available":true,"sample_count":2,"sample_errors":0,
                            "observed_wall_us":1000000,"observed_cpu_us":5000,"interval_wall_us":1000000,
                            "interval_cpu_us":5000,"resident_bytes":10000,"sampled_peak_resident_bytes":10000,"sample_age_us":0]
                    })
                try require(samples == 1, "Initialize the observation baseline")
                model.refresh()
                let output = try JSONSerialization.jsonObject(with: model.diagnosticReport()) as! [String: Any]
                let values = output["ui_resources"] as! [String: Any]
                try require(samples == 3 && values["available"] as? Bool == true && values["observed_cpu_us"] as? Int == 5000,
                    "Refresh and export UI resources even while backend is disabled")
                try require(f.client.calls.isEmpty && output["state"] == nil, "Sampling must not connect or route audio")
            }),
            ("first_start_requests_permission_without_routing", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("stopped")
                f.model.audioPermission.hasCompletedRequest = false
                f.model.start(); f.model.start(); f.model.requestAudioPermission()
                try require(f.model.audioPermission.requests == 1, "Duplicate clicks must not start more helpers")
                try require(f.client.calls.isEmpty && !f.model.canStart, "Permission wait must not start audio")
                try require(!FileManager.default.fileExists(atPath: f.url.path), "Permission alone must not save an active route")
                f.model.audioPermission.isBusy = false
                f.model.audioPermission.hasCompletedRequest = true
                try f.update("stopped")
                try require(f.client.calls.isEmpty, "Finishing permission must not automatically start audio")
                f.model.start()
                try require(f.client.calls == ["start"], "Only an explicit next click starts audio")
            }),
            ("cancelled_permission_needs_a_new_request", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("stopped")
                f.model.audioPermission.hasCompletedRequest = false
                f.model.start(); f.model.audioPermission.cancel(); f.model.start()
                try require(f.model.audioPermission.requests == 2 && f.client.calls.isEmpty, "Cancellation must not imply completion")
            }),
            ("permission_can_precede_service_registration", {
                let f = try Fixture(); defer { f.clean() }
                f.serviceStatus = .notRegistered
                f.model.refresh(); f.model.requestAudioPermission()
                try require(f.model.audioPermission.requests == 1 && f.client.calls.isEmpty, "Permission setup does not require enabling the service")
            }),
            ("unknown_or_active_route_blocks_permission_request", {
                let f = try Fixture(); defer { f.clean() }
                f.model.requestAudioPermission()
                try require(f.model.audioPermission.requests == 0, "An enabled service of unknown state may already be routing")
                for phase in ["starting", "restoring", "running", "stopping"] {
                    try f.update(phase); f.model.requestAudioPermission()
                }
                try require(f.model.audioPermission.requests == 0, "Never prepare permission over an active route")
            }),
            ("command_in_flight_blocks_permission_request", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("stopped"); f.model.start(); f.model.requestAudioPermission()
                try require(f.model.audioPermission.requests == 0, "Audio command and permission request must not overlap")
            }),
            ("unknown_state_can_stop", {
                let f = try Fixture(); defer { f.clean() }
                f.model.refresh()
                try require(f.model.canStop && !f.model.canStart, "Unknown backend state must keep stop available, never start")
                f.model.stop()
                try require(try !f.saved().routingEnabled, "Stop marker must be saved before its reply")
                try require(f.client.calls == ["stop"], "Unknown state must still send the stop command")
            }),
            ("failed_route_can_stop", {
                let f = try Fixture(); defer { f.clean() }
                try SavedRoute(application: f.app, outputUID: "preferred", routingEnabled: true).save(to: f.url)
                try f.update("failed")
                try require(f.model.canStop, "Failed route must allow disabling future restoration")
                f.model.stop()
                try require(try !f.saved().routingEnabled, "A failed route's stop must persist")
            }),
            ("startup_failure_message_and_diagnostics_share_the_actual_error", {
                let f = try Fixture(); defer { f.clean() }
                f.model.refresh()
                try f.client.replyState(f.snapshot("failed", routeError:"Create selected process tap: OSStatus -50"))
                try require(f.model.routeFailureMessage?.contains("系统音频权限") == true &&
                    f.model.routeFailureMessage?.contains("-50") == true, "Startup failure must offer a relevant action and error code")
                let diagnostic = try f.diagnostic()
                let state = diagnostic["state"] as! [String: Any]
                try require(state["audio_operation"] as? String == "create_process_tap" && state["os_status"] as? Int == -50,
                    "Export and visible failure must refer to the same backend state")
                try f.update("running")
                try require(f.model.routeFailureMessage == nil, "An old failure must disappear after successful reconnection")
            }),
            ("malformed_state_clears_previous_display", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("running")
                try require(f.model.statusText == "英文实验处理已开启", "Set up a real running display")
                f.model.refresh(); try f.client.replyState(Data("{}".utf8))
                try require(f.model.state == nil && f.model.canStop && !f.model.canStart, "Malformed replies must invalidate the previous running state")
                try require(f.model.message == "无法读取后台状态", "Malformed state must be visible")
            }),
            ("read_before_stop_cannot_restore_running_display", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("running")
                f.model.refresh()
                f.model.stop()
                try f.client.replyCommand("stop")
                try f.client.replyState(f.snapshot("running", output: "backup", preferred: "backup"))
                try require(f.model.state?.preferredOutputUID != "backup", "A pre-stop reply cannot overwrite current route state")
                try require(f.client.states.count == 1, "Discarded pre-stop reply must trigger a fresh read")
                try f.client.replyState(f.snapshot("stopped"))
                try require(try !f.saved().routingEnabled && !f.model.canStop, "Confirmed stop stays persisted and inactive")
            }),
            ("read_before_start_cannot_confirm_save", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("stopped")
                f.model.refresh(); f.model.start()
                try f.client.replyCommand("start")
                try f.client.replyState(f.snapshot("running"))
                try require(!FileManager.default.fileExists(atPath: f.url.path), "A pre-start snapshot cannot confirm persistence")
                try f.client.replyState(f.snapshot("running"))
                try require(try f.saved().routingEnabled, "A fresh running reply confirms persistence")
            }),
            ("temporary_output_preserves_saved_preference", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("stopped"); f.model.start(); try f.client.replyCommand("start")
                try f.client.replyState(f.snapshot("running", output: "backup"))
                try require(try f.saved().outputUID == "preferred", "Automatic fallback must save the confirmed preference")
                try require(f.defaults.string(forKey: "selectedOutput") == "preferred", "Defaults retain preference")
                f.model.stop()
                try require(try !f.saved().routingEnabled && f.saved().outputUID == "preferred", "Stop preserves preference while disabling restoration")
            }),
            ("switch_saved_only_after_confirmation", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("stopped"); f.model.start(); try f.client.replyCommand("start")
                try f.client.replyState(f.snapshot("running"))
                f.model.selectedOutput = "backup"; f.model.switchOutput(); try f.client.replyCommand("switch")
                try f.client.replyState(f.snapshot("running", switching: true))
                try require(try f.saved().outputUID == "preferred", "An accepted switch command is not completion")
                try f.update("running", output: "backup", preferred: "backup")
                try require(try f.saved().outputUID == "backup", "Confirmed manual switch saves the new preference")
            }),
            ("disk_error_still_stops", {
                let f = try Fixture(blockWrites: true); defer { f.clean() }
                try f.update("running"); f.model.stop()
                try require(f.client.calls == ["stop"] && f.model.settingsMessage != nil, "Disk failure must not prevent the stop request")
                try f.client.replyCommand("stop"); try f.client.replyState(f.snapshot("stopped"))
                try require(!f.model.busy && f.model.settingsMessage != nil, "Persistence warning survives successful runtime stop")
            }),
            ("processing_failure_preserves_pending_output_save", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("stopped"); f.model.start(); try f.client.replyCommand("start")
                try f.client.replyState(f.snapshot("running"))
                f.model.selectedOutput = "backup"; f.model.switchOutput(); try f.client.replyCommand("switch")
                // The switch acknowledgment has arrived, but its state read is still pending.
                f.model.toggleProcessing(); try f.client.replyCommand("processing", success: false)
                try f.client.replyState(f.snapshot("running", output: "backup", preferred: "backup"))
                try f.client.replyState(f.snapshot("running", output: "backup", preferred: "backup"))
                try require(try f.saved().outputUID == "backup", "An unrelated processing failure cannot discard a confirmed output change")
            }),
            ("stop_timeout_keeps_disabled_configuration", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("running"); f.model.stop(); try f.client.replyCommand("stop", success: false)
                try f.client.failState()
                try require(try !f.saved().routingEnabled && f.model.canStop && !f.model.busy, "Failed delivery keeps stop saved and retry available")
            }),
            ("diagnostic_cleared_after_bad_reply", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("running")
                try require(try f.diagnostic()["snapshot_available"] as? Bool == true, "Running query must supply diagnostic snapshot")
                f.model.refresh(); try f.client.replyState(Data("{}".utf8))
                try require(try f.diagnostic()["state"] == nil, "Malformed reply must clear previous diagnostic snapshot")
            }),
            ("diagnostic_cleared_after_disconnect", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("running"); f.model.refresh(); try f.client.failState()
                try require(try f.diagnostic()["snapshot_available"] as? Bool == false, "Disconnected backend cannot export old optimizing state")
            }),
            ("diagnostic_operation_requires_fresh_reply", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("running"); f.model.refresh(); f.model.toggleProcessing()
                try require(try f.diagnostic()["state"] == nil, "A command invalidates previous diagnostic state")
                try f.client.replyCommand("processing"); try f.client.replyState(f.snapshot("running"))
                try require(try f.diagnostic()["state"] == nil, "Pre-command reply cannot repopulate diagnostic state")
                try f.client.replyState(f.snapshot("running"))
                try require(try f.diagnostic()["snapshot_available"] as? Bool == true, "Fresh reply restores diagnostic availability")
            }),
            ("diagnostic_without_service_does_not_connect", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("running"); f.serviceStatus = .notRegistered; f.model.refresh()
                let result = try f.diagnostic()
                try require(result["service_enabled"] as? Bool == false && result["snapshot_available"] as? Bool == false,
                    "Disabled service must export explicit unavailability")
                try require(f.client.states.isEmpty && f.client.calls.isEmpty, "Export must not query or register a service")
            }),
            ("disabled_service_does_not_reconnect", {
                let f = try Fixture(); defer { f.clean() }
                try f.update("running"); f.model.refresh()
                f.serviceStatus = .notRegistered; f.model.refresh()
                try require(f.model.state == nil && !f.model.canStop && !f.model.canStart && f.client.states.isEmpty, "Disabled service must clear state and cancel requests")
            })
        ]
        var results: [[String: String]] = []
        for (name, run) in tests {
            do { try await run(); results.append(["scenario":name,"status":"passed"]) }
            catch { results.append(["scenario":name,"status":"failed","error":String(describing: error)]) }
        }
        let passed = results.allSatisfy { $0["status"] == "passed" }
        let data = try JSONSerialization.data(withJSONObject: ["status":passed ? "passed":"failed", "simulated_ipc":true, "scenarios":results], options:[.prettyPrinted,.sortedKeys])
        print(String(decoding: data, as: UTF8.self))
        if !passed { exit(1) }
    }
}
