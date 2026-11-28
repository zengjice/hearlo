import Foundation

struct DiagnosticTestFailure: Error { let message: String }

@main
struct DiagnosticsTests {
    static func require(_ value: Bool, _ message: String) throws {
        if !value { throw DiagnosticTestFailure(message: message) }
    }
    static func snapshot(_ value: [String: Any]) throws -> DiagnosticSnapshot {
        try DiagnosticSnapshot(data: JSONSerialization.data(withJSONObject: value), capturedAt: Date(timeIntervalSince1970: 100))
    }
    static func report(_ snapshot: DiagnosticSnapshot?) throws -> (Data, [String: Any]) {
        let data = try DiagnosticSnapshot.report(snapshot: snapshot, serviceEnabled: true, approvalRequired: false,
            now: Date(timeIntervalSince1970: 112))
        return (data, try JSONSerialization.jsonObject(with: data) as! [String: Any])
    }
    static func healthyState() -> [String: Any] {
        ["phase":"running", "processing_requested":true, "processing_model":"qwen-metal", "processing_strength":"strong",
         "has_audio":true, "waiting_for_source":false, "switching":false, "probe_age_us":10000,
         "probe":["event":"progress", "nonzero_input_frames":48000,
            "playback":["device_sample_rate":48000,"dsp_sample_rate":48000,
                "applied_gain":["revision":3,"frames":48000,"signal_frames":40000,"attenuated_frames":9600,"deep_frames":4800,"accepted_spans":4,"expired_spans":0]],
            "analysis":["detector":["state":"ready","applied_model":"qwen-metal","applied_strength":"strong","applied_control_revision":3,
                "request_timing":["model":"qwen-metal","backend":"ggml-metal-f32","configuration":["revision":3,"succeeded":50]]]]]]
    }
    static func health(_ state: [String: Any], elapsed: TimeInterval = 0) throws -> ProcessingHealth {
        try snapshot(state).processingHealth(at: Date(timeIntervalSince1970:100+elapsed))
    }
    static func main() throws {
        if CommandLine.arguments.count == 4 && CommandLine.arguments[1] == "--convert" {
            let snapshot = try DiagnosticSnapshot(data: Data(contentsOf: URL(fileURLWithPath: CommandLine.arguments[2])))
            let data = try DiagnosticSnapshot.report(snapshot: snapshot, serviceEnabled: true, approvalRequired: false)
            try data.write(to: URL(fileURLWithPath: CommandLine.arguments[3]), options: [.atomic])
            return
        }
        let sentinel = "PRIVATE_SENTINEL_会议内容_设备序列号_/Users/private"
        let tests: [(String, () throws -> Void)] = [
            ("idle_recovery_waiting_is_neutral", {
                var state = healthyState()
                state["phase"] = "waiting_for_source"
                state["probe"] = ["event":"source_observed", "source_activity":["state":"idle", "playing_processes":0]]
                try require(try health(state).code == "waiting_for_source" && !health(state).attention && !health(state).inferenceObserved,
                    "An idle recovery should report waiting without claiming playback or inference")
                state["probe"] = ["event":"source_observed", "source_activity":["state":"unknown"], "source_scan_pending_ms":1500]
                try require(try health(state).code == "source_check_pending" && !health(state).attention && !health(state).inferenceObserved,
                    "Slow source discovery is distinct from a failed audio route")
                state["phase"] = "failed"
                state["error"] = "Audio callback progress deadline expired"
                state["failure_progress"] = ["snapshot_event":"route_prepared", "watchdog_phase":"activating", "frames":0]
                let (_, output) = try report(snapshot(state))
                let failure = (output["state"] as! [String: Any])["failure_progress"] as! [String: Any]
                try require(failure["snapshot_event"] as? String == "route_prepared" && failure["watchdog_phase"] as? String == "activating",
                    "An activation timeout should identify the last startup event")
            }),
            ("confirmed_source_idle_is_neutral_but_failures_stay_visible", {
                var state = healthyState()
                var probe = state["probe"] as! [String: Any]
                probe["source_activity"] = ["state":"idle", "observation_age_us":100000,
                    "playing_processes":0, "selected_processes":1, "private_process":sentinel,
                    "unresolved_processes":1, "unresolved_playing_processes":0]
                state["probe"] = probe; state["has_audio"] = false; state["waiting_for_source"] = true
                try require(try health(state).code == "source_idle" && !health(state).attention && !health(state).inferenceObserved,
                    "Stopped playback is normal waiting, not inferred model activity")
                state["probe_age_us"] = 200000
                try require(try health(state, elapsed: 0.05).code == "source_idle",
                    "Idle remains current within the total age limit")
                try require(try health(state, elapsed: 0.15).code == "no_audio",
                    "Count both transport age and time spent in the UI snapshot")
                state["probe_age_us"] = 320000
                try require(try health(state).code == "no_audio",
                    "A newly received snapshot may already have stale idle evidence")
                let (data, exported) = try report(snapshot(state))
                try require(!String(decoding:data,as:UTF8.self).contains(sentinel), "Source diagnostics retain only status and counts")
                let exportedState = exported["state"] as? [String: Any]
                let exportedProbe = exportedState?["probe"] as? [String: Any]
                let activity = exportedProbe?["source_activity"] as? [String: Any]
                try require(activity?["unresolved_processes"] as? Int == 1 &&
                    activity?["unresolved_playing_processes"] as? Int == 0, "Export both unresolved process counts")
                try require(try health(state, elapsed:3).code == "stale_snapshot", "Idle cannot hide a frozen bridge snapshot")
                state["phase"] = "failed"; state["error"] = "Audio callback progress deadline expired"
                state["idle_recovery_attempts"] = 1
                let (_, failedReport) = try report(snapshot(state))
                try require((failedReport["state"] as? [String: Any])?["idle_recovery_attempts"] as? Int == 1,
                    "Keep the completed idle restart count in the failure export")
                try require(try health(state).code == "route_failed" && health(state).attention,
                    "A real route failure takes priority over old idle data")
                try require(!DiagnosticSnapshot.routeFailureMessage(state["error"] as? String).contains("尚未识别"),
                    "A known callback deadline has an actionable explanation")
                state["phase"] = "running"; state["error"] = NSNull()
                for source in [["state":"playing", "playing_processes":1, "observation_age_us":0],
                               ["state":"idle", "playing_processes":0, "observation_age_us":500000],
                               ["state":"unknown"]] as [[String: Any]] {
                    probe["source_activity"] = source; state["probe"] = probe
                    try require(try health(state).code == "no_audio", "Unconfirmed idle cannot hide missing audio")
                }
            }),
            ("sleep_ages_idle_and_historical_diagnostics", {
                var state = healthyState()
                var probe = state["probe"] as! [String: Any]
                probe["source_activity"] = ["state":"idle", "observation_age_us":100000, "playing_processes":0]
                state["probe"] = probe
                state["waiting_for_source"] = true
                let sampledAt: UInt64 = 5_000_000
                state["snapshot_uptime_us"] = sampledAt
                try require(try health(state).code == "no_audio",
                    "An older Bridge using an awake-only clock cannot certify current idle")
                state.removeValue(forKey: "snapshot_uptime_us")
                state["snapshot_continuous_us"] = sampledAt
                let idle = try snapshot(state)
                let now = idle.capturedAt
                try require(idle.processingHealth(at: now, continuousUs: sampledAt + 20_000).code == "source_idle",
                    "A fresh observation remains valid")
                let wake = sampledAt + 3_600_020_000
                try require(idle.processingHealth(at: now, continuousUs: wake).code == "stale_snapshot",
                    "An hour asleep expires idle even when wall time is unchanged")
                let data = try DiagnosticSnapshot.report(snapshot: idle, serviceEnabled: true, approvalRequired: false,
                    now: now, lastActiveSnapshot: idle, continuousUs: wake)
                let value = try JSONSerialization.jsonObject(with: data) as! [String: Any]
                let historical = value["last_active_snapshot"] as! [String: Any]
                try require(value["snapshot_age_seconds"] as? Double == 3600.02 &&
                    historical["snapshot_age_seconds"] as? Double == 3600.02,
                    "Both current and historical exported ages include sleep")
            }),
            ("mute_is_preserved_in_requested_and_applied_diagnostics", {
                var state=healthyState();state["processing_strength"]="mute"
                var probe=state["probe"] as! [String:Any]
                var analysis=probe["analysis"] as! [String:Any]
                var detector=analysis["detector"] as! [String:Any]
                detector["applied_strength"]="mute";analysis["detector"]=detector;probe["analysis"]=analysis;state["probe"]=probe
                let (_, value)=try report(snapshot(state));let saved=value["state"] as! [String:Any]
                let savedProbe=saved["probe"] as! [String:Any]
                let savedAnalysis=savedProbe["analysis"] as! [String:Any]
                try require(saved["processing_strength"] as? String == "mute" &&
                    (savedAnalysis["detector"] as! [String:Any])["applied_strength"] as? String == "mute",
                    "Requested and applied mute must survive the diagnostic allowlist")
                try require(try health(state).code == "attenuation_observed", "Mute uses current applied-gain evidence")
            }),
            ("effect_audio_and_identifiers_never_enter_ordinary_diagnostics", {
                let (data, value) = try report(snapshot(["effect_sample":["state":"ending","frames":960000,
                    "retained_segments":4,"marker_count":1,"session_id":sentinel,"error":sentinel,"audio":sentinel,"gain_curve":[0.5]]]))
                let state = value["state"] as! [String:Any]
                let sample = state["effect_sample_status"] as! [String:Any]
                try require(sample["state"] as? String == "ending" && sample["retained_segments"] as? Int == 4 && sample["marker_count"] as? Int == 1 && sample["frames"] as? Int == 960000 &&
                    !String(decoding:data,as:UTF8.self).contains(sentinel) && sample["gain_curve"] == nil,
                    "Only sampling status and counts cross the normal export boundary")
            }),
            ("headset_format_and_callback_budget_are_diagnosable", {
                let (_, report) = try report(snapshot(["phase":"failed", "error":"Unsupported output callback frames: 512 at 24000",
                    "probe":["playback":["device_sample_rate":24000,"dsp_sample_rate":48000,"output_channels":1,"callback_frames":512]]]))
                let state = report["state"] as! [String:Any]
                let playback = (state["probe"] as! [String:Any])["playback"] as! [String:Any]
                try require(state["observed_callback_frames"] as? Int == 512 && state["observed_sample_rate_hz"] as? Int == 24000 &&
                    playback["output_channels"] as? Int == 1 && playback["callback_frames"] as? Int == 512 &&
                    DiagnosticSnapshot.routeFailureMessage("Unsupported output callback frames: 512 at 24000").contains("21.33ms"),
                    "A supported low rate must not hide an unsupported callback duration")
                for suffix in [sentinel,"512 at "+sentinel,"512 at 0","0512 at 24000","512 at 24000 at 2"] {
                    let message="Unsupported output callback frames: "+suffix
                    let (data, value) = try self.report(snapshot(["error":message]))
                    try require(!String(decoding:data,as:UTF8.self).contains(sentinel) &&
                        (value["state"] as! [String:Any])["observed_callback_frames"] == nil,
                        "Only canonical numeric callback details cross the privacy boundary")
                }
            }),
            ("selfcheck_requires_current_inference_and_actual_nonzero_attenuation", {
                var state=healthyState()
                try require(try health(state).code == "attenuation_observed", "Real attenuation is observable")
                var probe=state["probe"] as! [String:Any]; var playback=probe["playback"] as! [String:Any]
                var gain=playback["applied_gain"] as! [String:Any]
                gain["deep_frames"]=0;gain["attenuated_frames"]=0;playback["applied_gain"]=gain;probe["playback"]=playback;state["probe"]=probe
                try require(try health(state).code == "weakening_not_observed", "Accepted spans alone are not success")
                gain["accepted_spans"]=0;playback["applied_gain"]=gain;probe["playback"]=playback;state["probe"]=probe
                try require(try health(state).code == "no_decisions", "Do not diagnose lack of fillers as a model fault")
                gain["expired_spans"]=3;playback["applied_gain"]=gain;probe["playback"]=playback;state["probe"]=probe
                try require(try health(state).code == "decisions_late", "Explain missed playback deadlines")
                gain["deep_frames"]=4800;gain["revision"]=2;playback["applied_gain"]=gain;probe["playback"]=playback;state["probe"]=probe
                try require(try health(state).code == "gain_pending", "Previous model effects cannot certify current configuration")
            }),
            ("selfcheck_prioritizes_route_and_input_over_old_gpu_status", {
                var state=healthyState()
                try require(try health(state,elapsed:3).code == "stale_snapshot", "Frozen snapshots expire")
                state["has_audio"]=false
                try require(try health(state).code == "no_audio", "No source signal is distinct from no model decisions")
                state["phase"]="failed";state["error"]="Unsupported audio sample rate: 24000.000000";state["probe_age_us"]=1448307573
                try require(try health(state).code == "route_failed" && !health(state).inferenceObserved, "AirPods failure cannot be masked by a previous GPU backend")
                state["phase"]="running";state["probe_age_us"]=10000;state["processing_requested"]=false
                try require(try health(state).code == "bypassed", "Explicit pause is not diagnosed as no detection")
            }),
            ("sample_rate_is_exported_without_identifiers", {
                let message="Unsupported audio sample rate: 24000.000000"
                let (_,output)=try report(snapshot(["phase":"failed","error":message]))
                let state=output["state"] as! [String:Any]
                try require(state["observed_sample_rate_hz"] as? Double == 24000 &&
                    DiagnosticSnapshot.routeFailureMessage(message).contains("24000 Hz"), "Display/export actual device rate")
                for raw in [sentinel,"nan","inf","-1","1e99","24000 " + sentinel] {
                    let (data,value)=try report(snapshot(["error":"Unsupported audio sample rate: " + raw]))
                    try require((value["state"] as! [String:Any])["observed_sample_rate_hz"] == nil &&
                        !String(decoding:data,as:UTF8.self).contains(sentinel), "Invalid rate details remain private")
                }
            }),
            ("previous_active_snapshot_is_explicitly_historical", {
                let active=try snapshot(healthyState())
                let failed=try snapshot(["phase":"failed","error":"Unsupported audio sample rate: 24000.000000"])
                let data=try DiagnosticSnapshot.report(snapshot:failed, serviceEnabled:true,approvalRequired:false,
                    now:Date(timeIntervalSince1970:200),lastActiveSnapshot:active)
                let output=try JSONSerialization.jsonObject(with:data) as! [String:Any]
                let old=output["last_active_snapshot"] as! [String:Any]
                try require(old["is_current"] as? Bool == false && old["snapshot_age_seconds"] as? Double == 100 &&
                    (output["processing_health"] as! [String:Any])["code"] as? String == "route_failed", "Historical success never replaces current failure")
            }),
            ("actual_qwen_backend_survives_export", {
                let (_, output) = try report(snapshot(["processing_model":"qwen-metal", "probe":["analysis":["detector":[
                    "state":"ready", "applied_model":"qwen-metal", "request_timing":["model":"qwen-metal", "backend":"ggml-metal-f32", "success_maximum_us":30200]]]]]))
                let state = output["state"] as! [String: Any]
                let detector = (((state["probe"] as! [String: Any])["analysis"] as! [String: Any])["detector"] as! [String: Any])
                let timing = detector["request_timing"] as! [String: Any]
                try require(state["processing_model"] as? String == "qwen-metal" && timing["backend"] as? String == "ggml-metal-f32" &&
                    timing["success_maximum_us"] as? Int == 30200, "Export requested model, acknowledged backend, and timing")
            }),
            ("source_stream_isolation_counts_survive_without_device_identity", {
                let (data, output) = try report(snapshot(["probe":["event":"progress", "source_input_streams":1,
                    "disabled_physical_input_streams":2, "device_uid":sentinel]]))
                let probe = (output["state"] as! [String: Any])["probe"] as! [String: Any]
                try require(probe["source_input_streams"] as? Int == 1 && probe["disabled_physical_input_streams"] as? Int == 2,
                    "Export the verified source and excluded input counts")
                try require(!String(decoding: data, as: UTF8.self).contains(sentinel), "No device identity in stream counts")
            }),
            ("startup_core_audio_operation_and_signed_status_survive_export", {
                let operations = ["Create selected process tap":"create_process_tap", "Create private aggregate":"create_aggregate",
                    "Configure private aggregate sample rate":"configure_aggregate_rate", "Read Core Audio property":"read_property",
                    "Create audio callback":"create_callback", "Start audio I/O":"start_io",
                    "Configure source input streams":"configure_source_inputs", "Verify source input streams":"verify_source_inputs"]
                for (action, expected) in operations {
                    for code in [Int32.min, -50, 1, Int32.max] {
                        let message = "\(action): OSStatus \(code)"
                        let (_, output) = try report(snapshot(["phase":"failed", "error":message]))
                        let state = output["state"] as! [String: Any]
                        try require(state["error_reason"] as? String == "core_audio_failure" &&
                            state["audio_operation"] as? String == expected && state["os_status"] as? Int32 == code,
                            "A real startup operation and bounded signed code must remain diagnosable")
                        try require(DiagnosticSnapshot.routeFailureMessage(message).contains(String(code)),
                            "The local failure message must retain the same numeric code")
                    }
                }
            }),
            ("malformed_startup_status_and_unknown_operations_remain_private", {
                let invalid = ["0", "-0", "01", "+1", "-01", " 1", "1 ", "1.0", "2147483648", "-2147483649", sentinel]
                let messages = invalid.map { "Create selected process tap: OSStatus " + $0 } +
                    [sentinel + ": OSStatus -50", "Create selected process tap: OSStatus -50 " + sentinel]
                for message in messages {
                    let (data, output) = try report(snapshot(["phase":"failed", "error":message]))
                    let state = output["state"] as! [String: Any]
                    try require(state["error_reason"] as? String == "unknown" && state["os_status"] == nil && state["audio_operation"] == nil,
                        "Do not accept malformed numeric strings or arbitrary operation names")
                    try require(!String(decoding: data, as: UTF8.self).contains(sentinel) &&
                        !DiagnosticSnapshot.routeFailureMessage(message).contains(sentinel), "Private details must not leak")
                }
            }),
            ("startup_device_constraints_and_private_identifiers_are_classified", {
                let cases = ["Invalid playback worker period":"invalid_playback_period",
                    "S0 probe supports 44.1/48kHz device rates":"unsupported_sample_rate",
                    "S0 probe requires exactly two channels":"unsupported_channel_count",
                    "S0 probe requires Float32 streams at the device sample rate":"unsupported_stream_format",
                    "S0 probe requires an output-only device; duplex stream selection is pending":"unsupported_duplex_output",
                    "Cannot isolate the stereo source from physical inputs":"source_input_layout_unknown",
                    "Physical input streams were not disabled":"physical_input_disable_failed",
                    "S0 output composition must not open physical input streams":"unsupported_aggregate_inputs",
                    "Aggregate input/output sample rates must match":"route_sample_rate_mismatch",
                    "Output sample rate changed while creating the private route":"output_rate_changed_during_setup",
                    "Output route changed during setup":"output_route_changed_during_setup",
                    "Output buffer exceeds the playback worker capacity":"unsupported_output_buffer",
                    "Audio device is not installed or connected: " + sentinel:"output_unavailable",
                    "Another audio worker owns this route: " + sentinel:"route_in_use",
                    "Target process has not registered an audio output stream":"source_process_not_ready"]
                for (message, reason) in cases {
                    let (data, output) = try report(snapshot(["phase":"failed", "error":message]))
                    try require((output["state"] as! [String: Any])["error_reason"] as? String == reason,
                        "Device and startup constraints must remain distinguishable")
                    try require(!String(decoding: data, as: UTF8.self).contains(sentinel) &&
                        !DiagnosticSnapshot.routeFailureMessage(message).contains(sentinel), "Device identity must not leak")
                }
            }),
            ("startup_scheduling_statuses_are_exact_and_bounded", {
                let prefix = "Playback worker could not establish real-time scheduling/workgroup: "
                for (suffix, valid) in [("0/0", true), ("5/-50", true), ("2147483647/-2147483648", true),
                                        ("5", false), ("5/0/0", false), ("05/0", false), ("5/2147483648", false), (sentinel, false)] {
                    let (data, output) = try report(snapshot(["phase":"failed", "error":prefix + suffix]))
                    let state = output["state"] as! [String: Any]
                    try require(state["error_reason"] as? String == (valid ? "playback_scheduling_failure" : "unknown"),
                        "Scheduling error codes must be canonical signed integers")
                    try require((state["realtime_status"] != nil) == valid && (state["workgroup_status"] != nil) == valid,
                        "Invalid or absent codes must not acquire zero values")
                    try require(!String(decoding: data, as: UTF8.self).contains(sentinel), "Scheduling detail must remain private")
                }
            }),
            ("model_kind_comes_from_bundle_and_is_allowlisted", {
                let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
                defer { try? FileManager.default.removeItem(at: directory) }
                let kinds: [Any?] = ["legacy-tcn", "raw10", "mfa-linear", nil, sentinel, true, 17]
                for kind in kinds {
                    let url = directory.appendingPathComponent(UUID().uuidString + ".bundle")
                    let contents = url.appendingPathComponent("Contents")
                    try FileManager.default.createDirectory(at: contents, withIntermediateDirectories: true)
                    var info: [String: Any] = ["CFBundleIdentifier":"com.gravtice.hearlo.tests.\(UUID().uuidString)"]
                    info["HearloModelKind"] = kind
                    try PropertyListSerialization.data(fromPropertyList: info, format: .xml, options: 0)
                        .write(to: contents.appendingPathComponent("Info.plist"))
                    guard let bundle = Bundle(url: url) else { throw DiagnosticTestFailure(message: "Missing test bundle") }
                    let data = try DiagnosticSnapshot.report(snapshot: snapshot(["model_kind":sentinel]),
                        serviceEnabled: true, approvalRequired: false, bundle: bundle)
                    let output = try JSONSerialization.jsonObject(with: data) as! [String: Any]
                    let expected = ["legacy-tcn", "raw10", "mfa-linear"].contains(kind as? String ?? "")
                        ? kind as! String : "unknown"
                    try require(output["model_kind"] as? String == expected,
                        "Model identity must come from signed bundle metadata, not the worker snapshot")
                    try require(!String(decoding: data, as: UTF8.self).contains(sentinel),
                        "Arbitrary model metadata must not leak into diagnostics")
                }
            }),
            ("rejection_reasons_are_numeric_and_optional", {
                func detection(_ input: [String: Any]) throws -> [String: Any] {
                    let (_, output) = try report(snapshot(["probe":["playback":["detection":input]]]))
                    let probe = (output["state"] as! [String: Any])["probe"] as! [String: Any]
                    return (probe["playback"] as! [String: Any])["detection"] as! [String: Any]
                }
                let counts = try detection(["rejected":6, "stale_stream":1, "stale_config":2, "invalid":3])
                try require(counts["rejected"] as? Int == 6 && counts["stale_stream"] as? Int == 1 &&
                    counts["stale_config"] as? Int == 2 && counts["invalid"] as? Int == 3,
                    "Export preserves rejection categories without changing the total")
                let old = try detection(["rejected":1])
                let bad = try detection(["stale_stream":-1, "stale_config":true, "invalid":sentinel])
                for key in ["stale_stream", "stale_config", "invalid"] {
                    try require(old[key] == nil && bad[key] == nil,
                        "Missing or invalid evidence must not be reported as zero")
                }
            }),
            ("digital_silence_counters_are_numeric_and_optional", {
                let (data, output) = try report(snapshot(["probe":["analysis":["detector":[
                    "state":"idle", "silence_pauses":3, "silence_resumes":2, "audio":sentinel]]]]))
                let probe = (output["state"] as! [String: Any])["probe"] as! [String: Any]
                let detector = (probe["analysis"] as! [String: Any])["detector"] as! [String: Any]
                try require(detector["state"] as? String == "idle" && detector["silence_pauses"] as? Int == 3 &&
                    detector["silence_resumes"] as? Int == 2 && !String(decoding: data, as: UTF8.self).contains(sentinel),
                    "Idle evidence contains only the allowlisted state and counts")
                let (_, missing) = try report(snapshot(["probe":["analysis":["detector":["silence_pauses":-1,"silence_resumes":true]]]]))
                let oldProbe = (missing["state"] as! [String: Any])["probe"] as! [String: Any]
                let oldDetector = (oldProbe["analysis"] as! [String: Any])["detector"] as! [String: Any]
                try require(oldDetector["silence_pauses"] == nil && oldDetector["silence_resumes"] == nil,
                    "Invalid or historical absence cannot be turned into zero counts")
            }),
            ("strength_is_allowlisted_and_legacy_absence_preserved", {
                let (_, output) = try report(snapshot(["processing_strength":"gentle", "probe":["analysis":["detector":[
                    "applied_strength":"strong", "applied_control_revision":3]]]]))
                let state = output["state"] as! [String: Any]
                let probe = state["probe"] as! [String: Any]
                let detector = (probe["analysis"] as! [String: Any])["detector"] as! [String: Any]
                try require(state["processing_strength"] as? String == "gentle" && detector["applied_strength"] as? String == "strong" &&
                    detector["applied_control_revision"] as? UInt64 == 3, "Requested and applied depth remain distinct")
                let (data, _) = try report(snapshot(["processing_strength":sentinel, "probe":["analysis":["detector":["applied_strength":sentinel]]]]))
                try require(!String(decoding: data, as: UTF8.self).contains(sentinel), "No arbitrary text in strength fields")
                let (_, old) = try report(snapshot([:]))
                try require((old["state"] as! [String: Any])["processing_strength"] == nil, "Old reports do not acquire fictitious strength")
            }),
            ("nonzero_frame_counts_are_optional_and_typed", {
                let (_, output) = try report(snapshot(["probe":["frames":1024,
                    "nonzero_input_frames":1000, "nonzero_output_frames":512]]))
                let probe = (output["state"] as! [String: Any])["probe"] as! [String: Any]
                try require(probe["nonzero_input_frames"] as? UInt64 == 1000 &&
                    probe["nonzero_output_frames"] as? UInt64 == 512, "Preserve observed nonzero frame counters")
                for value: Any in [true, -1, 1.5, sentinel, NSNull()] {
                    let (data, output) = try report(snapshot(["probe":["nonzero_input_frames":value,
                        "nonzero_output_frames":value]]))
                    let probe = (output["state"] as! [String: Any])["probe"] as! [String: Any]
                    try require(probe["nonzero_input_frames"] == nil && probe["nonzero_output_frames"] == nil,
                        "Invalid types must not become nonzero-frame evidence")
                    try require(!String(decoding: data, as: UTF8.self).contains(sentinel), "No raw content in numeric fields")
                }
                let (_, legacy) = try report(snapshot(["probe":["frames":1024]]))
                let old = (legacy["state"] as! [String: Any])["probe"] as! [String: Any]
                try require(old["nonzero_input_frames"] == nil && old["nonzero_output_frames"] == nil,
                    "Missing historical evidence must remain absent")
            }),
            ("failed_request_timing_is_correlated_and_private", {
                func failure(_ input: [String: Any]) throws -> (Data, [String: Any]) {
                    let (data, output) = try report(snapshot(["probe":["analysis":["detector":["request_timing":input]]]]))
                    let probe = (output["state"] as! [String: Any])["probe"] as! [String: Any]
                    let detector = (probe["analysis"] as! [String: Any])["detector"] as! [String: Any]
                    return (data, detector["request_timing"] as! [String: Any])
                }
                let input: [String: Any] = ["request_id":41,"elapsed_us":103000,"origin":"poll",
                    "outcome":"timed_out","callback_observed":true,"callback_arrival_us":150000,
                    "callback_mailbox_wait_us":300,"processing_wall_us":2000,"processing_cpu_us":1000,
                    "service_timing_valid":true,"audio":sentinel,"error":sentinel]
                let (data, timing) = try failure(["last_failure":input])
                let value = timing["last_failure"] as! [String: Any]
                try require(value.count == 10 && value["request_id"] as? Int == 41 &&
                    value["elapsed_us"] as? Int == 103000 && value["callback_arrival_us"] as? Int == 150000,
                    "A later callback must remain distinct from the original failure time")
                try require(!String(decoding: data, as: UTF8.self).contains(sentinel), "Failure export leaked private text")
                let (_, noCallback) = try failure(["last_failure":["request_id":41,"elapsed_us":103000,
                    "origin":"poll","outcome":"timed_out","callback_observed":false]])
                let unavailable = noCallback["last_failure"] as! [String: Any]
                try require(unavailable["callback_observed"] as? Bool == false &&
                    unavailable["processing_wall_us"] == nil, "No callback is not zero model cost")
                let (invalidData, invalid) = try failure(["last_failure":["request_id":true,"elapsed_us":-1,
                    "origin":sentinel,"outcome":sentinel,"callback_observed":1,"processing_wall_us":1.5]])
                let bad = invalid["last_failure"] as! [String: Any]
                try require(bad.count == 2 && bad["origin"] as? String == "unknown" &&
                    bad["outcome"] as? String == "unknown", "Reject malformed measurements and unknown enum prose")
                try require(!String(decoding: invalidData, as: UTF8.self).contains(sentinel), "Unknown failure values leaked")
                let (_, legacy) = try failure(["timed_out":1])
                try require(legacy["last_failure"] == nil, "Do not invent a failure breakdown for old reports")
            }),
            ("failure_progress_is_frozen_receive_side_evidence", {
                let (data, output) = try report(snapshot(["failure_progress":[
                    "snapshot_age_us":510000, "stream_epoch":1, "frames":9600, "progressed":true,
                    "snapshot_event":"progress", "watchdog_phase":"running", "path":sentinel]]))
                let fields = (output["state"] as! [String: Any])["failure_progress"] as! [String: Any]
                try require(fields.count == 7 && fields["snapshot_age_us"] as? Int == 510000 &&
                    fields["scope"] as? String == "supervisor_receive_clock_at_failure",
                    "Keep frozen failure age separate from export age")
                try require(!String(decoding: data, as: UTF8.self).contains(sentinel), "Failure progress leaked private data")
                let (badData, badOutput) = try report(snapshot(["failure_progress":[
                    "snapshot_age_us":-1, "stream_epoch":true, "frames":0.5, "progressed":1,
                    "snapshot_event":sentinel, "watchdog_phase":sentinel]]))
                let bad = (badOutput["state"] as! [String: Any])["failure_progress"] as! [String: Any]
                try require(bad.count == 3 && bad["snapshot_event"] as? String == "unknown" &&
                    bad["watchdog_phase"] as? String == "unknown", "Reject invalid ages, counts and enum prose")
                try require(!String(decoding: badData, as: UTF8.self).contains(sentinel), "Invalid metadata leaked")
                let (_, missing) = try report(snapshot([:]))
                try require((missing["state"] as! [String: Any])["failure_progress"] == nil,
                    "Old reports have no captured failure evidence, not zero failure age")
            }),
            ("control_stage_is_independent_and_private", {
                for stage in ["app_discovery", "tap_update", "idle"] {
                    let (data, output) = try report(snapshot(["control_stage":["stage":stage,
                        "stream_epoch":2, "path":sentinel, "frames":99999],
                        "probe":["event":"progress", "stream_epoch":2, "frames":512]]))
                    let state = output["state"] as! [String: Any]
                    let result = state["control_stage"] as! [String: Any]
                    try require(result.count == 2 && result["stage"] as? String == stage &&
                        result["stream_epoch"] as? Int == 2, "Preserve only fixed stage fields")
                    try require((state["probe"] as! [String: Any])["frames"] as? Int == 512,
                                "A stage must not invent callback progress")
                    try require(!String(decoding: data, as: UTF8.self).contains(sentinel), "Stage leaked private content")
                }
                let (data, output) = try report(snapshot(["control_stage":["stage":sentinel,"stream_epoch":true]]))
                let invalid = (output["state"] as! [String: Any])["control_stage"] as! [String: Any]
                try require(invalid.count == 1 && invalid["stage"] as? String == "unknown", "Reject invalid stage metadata")
                try require(!String(decoding: data, as: UTF8.self).contains(sentinel), "Unknown stage leaked")
                let (_, missing) = try report(snapshot([:]))
                try require((missing["state"] as! [String: Any])["control_stage"] == nil, "Legacy absence is not idle")
            }),
            ("controller_timeouts_are_optional_counts", {
                let (_, valid) = try report(snapshot(["controller_timeout_count":1]))
                try require((valid["state"] as! [String: Any])["controller_timeout_count"] as? UInt64 == 1,
                            "Keep the supervisor lifetime count")
                for value: Any in [-1, 0.5, true, "PRIVATE_COUNT_SENTINEL"] {
                    let (_, invalid) = try report(snapshot(["controller_timeout_count":value]))
                    try require((invalid["state"] as! [String: Any])["controller_timeout_count"] == nil,
                                "Reject invalid controller counts")
                }
                let (_, legacy) = try report(snapshot([:]))
                try require((legacy["state"] as! [String: Any])["controller_timeout_count"] == nil,
                            "Do not synthesize zero for an old snapshot")
            }),
            ("fixed_route_failure_reasons_survive_export", {
                let cases = [
                    "Audio callback progress deadline expired": "callback_progress_deadline",
                    "Audio supervisor heartbeat expired": "supervisor_heartbeat_deadline",
                    "Output switch deadline expired": "output_switch_deadline",
                    "Processing control pipe is unavailable": "control_pipe_unavailable",
                    "Audio worker diagnostics are unavailable": "diagnostics_unavailable",
                    "Audio worker event exceeded its size limit": "worker_event_size_limit",
                    "Cannot configure audio worker pipes": "worker_pipe_setup",
                    "Invalid audio callback progress": "invalid_callback_progress",
                    "Audio worker reported an unexpected stream epoch": "unexpected_stream_epoch",
                    "Malformed audio worker event": "invalid_worker_event",
                    "Processing changed outside a running route": "invalid_route_phase",
                    "Control stage changed outside a running route": "invalid_route_phase",
                    "Control stage changed after stopping": "invalid_route_phase",
                    "Invalid audio control stage": "invalid_worker_event",
                    "Invalid or excess audio route rebuild": "invalid_route_rebuild",
                    "Route teardown failed; terminating without rebuilding": "route_teardown_failed",
                    "Playback deadline or format changed; route rebuild limit reached": "route_rebuild_limit",
                    "Playback deadline or format changed; stopping route": "playback_deadline_or_format",
                    "Audio probe did not produce a valid continuous callback stream": "invalid_callback_stream",
                    "Target process exited; route stopped": "source_process_exited"
                ]
                for (message, reason) in cases {
                    let (data, report) = try report(snapshot(["phase":"failed", "error":message]))
                    let state = report["state"] as! [String: Any]
                    try require(state["error_reason"] as? String == reason && state["has_error"] as? Bool == true,
                                "Retain a useful fixed failure reason: \(reason)")
                    try require(!String(decoding: data, as: UTF8.self).contains(message), "Do not export error prose")
                    try require(state["unexpected_exit_status"] == nil, "Do not infer an exit status from another failure")
                }
            }),
            ("unknown_failure_content_remains_private", {
                for error: Any in [sentinel, "Audio callback progress deadline expired " + sentinel,
                                   ["message":sentinel], 9, true] {
                    let (data, report) = try report(snapshot(["error":error, "error_reason":sentinel]))
                    let state = report["state"] as! [String: Any]
                    try require(state["has_error"] as? Bool == true && state["error_reason"] as? String == "unknown",
                                "Unknown or malformed errors must not appear healthy or gain an invented reason")
                    try require(!String(decoding: data, as: UTF8.self).contains(sentinel), "Unknown error content leaked")
                }
                for input: [String: Any] in [[:], ["error":NSNull()], ["error":""]] {
                    let (_, report) = try report(snapshot(input))
                    let state = report["state"] as! [String: Any]
                    try require(state["error_reason"] as? String == "none" && state["has_error"] as? Bool == false,
                                "No error is distinct from an unclassified error")
                }
            }),
            ("unexpected_exit_status_is_exact_and_bounded", {
                for code in [0, 9, 143, 255] {
                    let (_, report) = try report(snapshot(["error":"Audio worker exited unexpectedly (\(code))"]))
                    let state = report["state"] as! [String: Any]
                    try require(state["error_reason"] as? String == "unexpected_worker_exit" &&
                                state["unexpected_exit_status"] as? Int == code, "Preserve an actual bounded status")
                }
                for value in ["-1", "256", "09", "+9", "9.0", "9 ", sentinel] {
                    let (data, report) = try report(snapshot(["error":"Audio worker exited unexpectedly (\(value))"]))
                    let state = report["state"] as! [String: Any]
                    try require(state["error_reason"] as? String == "unknown" && state["unexpected_exit_status"] == nil,
                                "Reject noncanonical or private exit fields")
                    try require(!String(decoding: data, as: UTF8.self).contains(sentinel), "Exit field leaked private content")
                }
            }),
            ("per_process_resources_and_ages_are_filtered", {
                let values: [String: Any] = ["available":true, "sample_count":3, "sample_errors":0,
                    "observed_wall_us":2000000, "observed_cpu_us":80000, "interval_wall_us":1000000,
                    "interval_cpu_us":20000, "resident_bytes":123456, "sampled_peak_resident_bytes":234567,
                    "sample_age_us":300000, "path":sentinel, "audio":sentinel]
                let data = try DiagnosticSnapshot.report(snapshot: snapshot(["resources":values,"probe_age_us":42000,
                    "probe":["resources":values,"analysis":["detector":["resources":values]]]]),
                    serviceEnabled: true, approvalRequired: false, uiResources: values)
                let result = try JSONSerialization.jsonObject(with: data) as! [String: Any]
                let state = result["state"] as! [String: Any]
                let probe = state["probe"] as! [String: Any]
                let detector = (probe["analysis"] as! [String: Any])["detector"] as! [String: Any]
                for source in [result["ui_resources"],state["resources"],probe["resources"],detector["resources"]] {
                    let value = source as! [String: Any]
                    try require(value.count == 10 && value["available"] as? Bool == true &&
                        value["interval_cpu_us"] as? Int == 20000 && value["sample_age_us"] as? Int == 300000,
                        "Preserve each process's CPU/RSS and age without unknown fields")
                }
                try require(state["probe_age_us"] as? Int == 42000, "Retain worker snapshot age separately from UI snapshot age")
                try require(!String(decoding: data, as: UTF8.self).contains(sentinel), "Resource fields leaked private content")
            }),
            ("missing_or_malformed_resources_cannot_claim_zero_cost", {
                let (_, missing) = try report(nil)
                try require(missing["ui_resources"] == nil, "Do not synthesize UI resource usage")
                let (_, result) = try report(snapshot(["resources":["available":true,"sample_count":true,
                    "sample_errors":-1,"resident_bytes":1.5,"observed_cpu_us":sentinel,"sample_age_us":500]]))
                let value = (result["state"] as! [String: Any])["resources"] as! [String: Any]
                try require(value.count == 2 && value["available"] as? Bool == false && value["sample_age_us"] as? Int == 500,
                    "Incomplete resource samples must be unavailable, with invalid values removed")
            }),
            ("request_breakdown_preserves_only_fixed_fields", {
                let fields: [String: Any] = ["request_id":634,"round_trip_us":64815,"processing_wall_us":1000,
                    "processing_cpu_us":800,"outside_processing_us":63815,"consumer_wait_us":35000,
                    "service_timing_valid":true,"reply_state":"discarded","audio":sentinel,"path":sentinel]
                let inputDetail: [String: Any] = [
                    "scope":"process_call_and_client_mailbox","timed_replies":634,"invalid_service_timings":0,
                    "consumed_replies":633,"discarded_replies":1,"pending_replies":0,
                    "last":fields,"slowest_reply":fields,"slowest_consumer":["request_id":-1,
                        "consumer_wait_us":true,"reply_state":sentinel,"service_timing_valid":1],"transcript":sentinel]
                let (data, result) = try report(snapshot(["probe":["analysis":["detector":["request_timing":["breakdown":inputDetail]]]]]))
                let probe = (result["state"] as! [String: Any])["probe"] as! [String: Any]
                let detector = (probe["analysis"] as! [String: Any])["detector"] as! [String: Any]
                let timing = detector["request_timing"] as! [String: Any]
                let detail = timing["breakdown"] as! [String: Any]
                let last = detail["last"] as! [String: Any]
                let invalid = detail["slowest_consumer"] as! [String: Any]
                try require(last.count == 8 && last["request_id"] as? Int == 634 && last["reply_state"] as? String == "discarded",
                    "Keep correlated request measurements and reply outcome")
                try require(detail["discarded_replies"] as? Int == 1 && detail["timed_replies"] as? Int == 634,
                    "Keep reply accounting separate from successful response accounting")
                try require(invalid.count == 1 && invalid["reply_state"] as? String == "unknown",
                    "Reject malformed measurement types")
                try require(!String(decoding: data, as: UTF8.self).contains(sentinel), "No private data in request breakdown")
            }),
            ("backlog_snapshot_preserves_only_fixed_measurements", {
                let (data, output) = try report(snapshot(["probe":["analysis":["detector":["last_backlog":[
                    "failure_count":2, "pending_blocks":8, "poll_gap_us":43000, "previous_wait_us":42000,
                    "requests":172, "completed":172, "pending_requests":0, "waited_for_detector":false,
                    "client_ready":true, "error":sentinel, "audio":[1,2,3], "thread_name":sentinel],
                    "backpressure_pauses":3, "backpressure_recoveries":2, "backpressure_aborts":1]]]]))
                let probe = (output["state"] as! [String: Any])["probe"] as! [String: Any]
                let detector = (probe["analysis"] as! [String: Any])["detector"] as! [String: Any]
                let backlog = detector["last_backlog"] as! [String: Any]
                try require(backlog.count == 9 && backlog["poll_gap_us"] as? Int == 43000 && backlog["client_ready"] as? Bool == true,
                    "Keep frozen numeric and boolean backlog evidence")
                try require(detector["backpressure_pauses"] as? Int == 3 && detector["backpressure_recoveries"] as? Int == 2 &&
                    detector["backpressure_aborts"] as? Int == 1,
                    "Keep transient bypass separate from detector failures")
                try require(!String(decoding: data, as: UTF8.self).contains(sentinel), "Backlog metadata must not leak private text")
                let (_, invalid) = try report(snapshot(["probe":["analysis":["detector":["last_backlog":[
                    "failure_count":true, "pending_blocks":-1, "poll_gap_us":sentinel,
                    "previous_wait_us":1.5, "client_ready":1],
                    "backpressure_pauses":true, "backpressure_recoveries":-1, "backpressure_aborts":sentinel]]]]))
                let badProbe = (invalid["state"] as! [String: Any])["probe"] as! [String: Any]
                let badDetector = (badProbe["analysis"] as! [String: Any])["detector"] as! [String: Any]
                try require((badDetector["last_backlog"] as! [String: Any]).isEmpty, "Reject malformed backlog measurements")
                try require(badDetector["backpressure_pauses"] == nil && badDetector["backpressure_recoveries"] == nil &&
                    badDetector["backpressure_aborts"] == nil,
                    "Bypass counters must be nonnegative counts")
            }),
            ("backpressure_abort_absence_is_not_zero", {
                for value: Any in [true, -1, 1.5, NSNull()] {
                    let (_, output) = try report(snapshot(["probe":["analysis":["detector":["backpressure_aborts":value]]]]))
                    let probe = (output["state"] as! [String: Any])["probe"] as! [String: Any]
                    let detector = (probe["analysis"] as! [String: Any])["detector"] as! [String: Any]
                    try require(detector["backpressure_aborts"] == nil, "Reject invalid abort counts")
                }
                let (_, output) = try report(snapshot(["probe":["analysis":["detector":["backpressure_pauses":3,"backpressure_recoveries":2]]]]))
                let probe = (output["state"] as! [String: Any])["probe"] as! [String: Any]
                let detector = (probe["analysis"] as! [String: Any])["detector"] as! [String: Any]
                try require(detector["backpressure_aborts"] == nil, "Do not invent legacy cancellation accounting")
            }),
            ("timing_histogram_is_bounded_and_private", {
                let bounds: [UInt64] = [1000,2000,5000,10000,20000,50000,100000]
                let buckets: [UInt64] = [0,1,0,0,0,0,0,0]
                func timing(_ value: [String: Any]) throws -> [String: Any] {
                    let (_, result) = try report(snapshot(["probe":["analysis":["detector":["request_timing":value]]]]))
                    let probe = (result["state"] as! [String: Any])["probe"] as! [String: Any]
                    let detector = (probe["analysis"] as! [String: Any])["detector"] as! [String: Any]
                    return detector["request_timing"] as! [String: Any]
                }
                let value = try timing(["scope":"submit_to_validated_reply","submitted":2,"succeeded":1,"timed_out":1,
                    "success_upper_bounds_us":bounds,"success_buckets":buckets,"error":sentinel])
                try require(value["success_buckets"] as? [UInt64] == buckets && value["success_upper_bounds_us"] as? [UInt64] == bounds,
                    "Valid fixed histogram must survive export")
                try require(value["timed_out"] as? Int == 1 && value["error"] == nil, "Keep timeout count without error text")
                for bad in [[sentinel] as [Any], Array(repeating: true, count: 8), Array(repeating: -1, count: 8), Array(repeating: 0, count: 9)] {
                    let result = try timing(["scope":sentinel,"success_upper_bounds_us":bounds,"success_buckets":bad])
                    try require(result["success_buckets"] == nil && result["scope"] as? String == "unknown", "Malformed histogram must not be exported")
                }
                let changed = try timing(["success_upper_bounds_us":[1,2,3,4,5,6,7],"success_buckets":buckets])
                try require(changed["success_buckets"] == nil, "Do not mislabel unknown histogram bounds")
            }),
            ("privacy_at_every_level", {
                let input: [String: Any] = ["phase":"running", "recovery":"idle", "application":sentinel,
                    "output_uid":sentinel, "preferred_output_uid":sentinel, "notice":sentinel, "error":sentinel,
                    "processing_requested":true, "worker_pid":54321, "transcript":sentinel, "pcm":[1,2,3],
                    "probe":["event":"progress", "frames":48000, "path":sentinel,
                        "playback":["played_frames":47999, "error":sentinel, "detection":["accepted":7,"text":sentinel],
                            "worker":["intervals":94,"error":sentinel]],
                        "analysis":["processed_frames":48000,"features":[1,2,3],
                            "detector":["state":"ready", "completed":100, "error":sentinel,"text":sentinel]]]]
                let (data, output) = try report(snapshot(input))
                let text = String(decoding: data, as: UTF8.self)
                for forbidden in [sentinel, "application", "output_uid", "worker_pid", "notice", "transcript", "pcm", "features", "\"text\"", "\"path\""] {
                    try require(!text.contains(forbidden), "Private field leaked: \(forbidden)")
                }
                let state = output["state"] as! [String: Any]
                let probe = state["probe"] as! [String: Any]
                let playback = probe["playback"] as! [String: Any]
                let detector = (probe["analysis"] as! [String: Any])["detector"] as! [String: Any]
                try require(state["phase"] as? String == "running" && state["has_error"] as? Bool == true, "Keep fixed state and error presence")
                try require(probe["frames"] as? Int == 48000 && playback["played_frames"] as? Int == 47999 && detector["completed"] as? Int == 100,
                    "Keep useful counts exactly")
                try require(detector["has_error"] as? Bool == true && output["snapshot_age_seconds"] as? Double == 12, "Preserve age and detector error presence")
            }),
            ("untrusted_strings_and_types_do_not_cross", {
                let (_, output) = try report(snapshot(["phase":sentinel,"recovery":sentinel,"retry_attempts":sentinel,
                    "processing_requested":1,"has_audio":sentinel,"switching":false,
                    "probe":["event":sentinel,"frames":sentinel,"callbacks":true,"layout_errors":-1,
                        "analysis":["samples":1.25,"enabled":0,"detector":["state":sentinel,"completed":[sentinel]]]]]))
                let state = output["state"] as! [String: Any]
                let probe = state["probe"] as! [String: Any]
                let analysis = probe["analysis"] as! [String: Any]
                try require(state["phase"] as? String == "unknown" && state["recovery"] as? String == "unknown", "Unknown enums must be replaced")
                try require(state["retry_attempts"] == nil && state["processing_requested"] == nil && state["has_audio"] == nil && state["switching"] as? Bool == false,
                    "Do not coerce strings/numbers into flags")
                try require(probe["callbacks"] == nil && probe["frames"] == nil && probe["layout_errors"] == nil && analysis["samples"] == nil && analysis["enabled"] == nil,
                    "Do not coerce booleans/negative/fractional/string counts")
                let data = try JSONSerialization.data(withJSONObject: output)
                try require(!String(decoding: data, as: UTF8.self).contains(sentinel), "Unknown values leaked")
            }),
            ("large_counters_and_signed_status", {
                let value = try snapshot(["probe":["frames":UInt64.max,
                    "playback":["worker":["realtime_status":-50,"workgroup_status":0,"intervals":UInt64.max,"workgroup_enabled":true]]]])
                let (_, output) = try report(value)
                let probe = (output["state"] as! [String: Any])["probe"] as! [String: Any]
                let worker = (probe["playback"] as! [String: Any])["worker"] as! [String: Any]
                try require((probe["frames"] as? NSNumber)?.stringValue == String(UInt64.max), "Do not lose 64-bit counter precision")
                try require(worker["realtime_status"] as? Int == -50 && worker["workgroup_enabled"] as? Bool == true, "Keep signed scheduling status")
            }),
            ("unavailable_is_not_zero_activity", {
                let (_, output) = try report(nil)
                try require(output["snapshot_available"] as? Bool == false && output["state"] == nil && output["snapshot_age_seconds"] == nil,
                    "Do not synthesize healthy or zero counters for unavailable backend")
                try require(output["physical_latency"] as? String == "not_measured", "Frame counters must not claim a latency result")
            }),
            ("malformed_input_rejected", {
                for text in ["{", "[]", "null"] {
                    var rejected = false
                    do { _ = try DiagnosticSnapshot(data: Data(text.utf8)) } catch { rejected = true }
                    try require(rejected, "Malformed snapshot must be rejected")
                }
            }),
            ("file_roundtrip_and_failure", {
                let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
                try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
                defer { try? FileManager.default.removeItem(at: directory) }
                let (data, _) = try report(snapshot(["phase":"failed", "error":sentinel]))
                let url = directory.appendingPathComponent("diagnostics.json")
                try data.write(to: url, options: .atomic)
                try require(try Data(contentsOf: url) == data, "Export bytes changed")
                var rejected = false
                do { try data.write(to: url.appendingPathComponent("invalid.json"), options: .atomic) } catch { rejected = true }
                try require(rejected, "Write failure must be reported")
                try require(try Data(contentsOf: url) == data, "Failed save altered previous export")
            })
        ]
        var results: [[String: String]] = []
        for (name, run) in tests {
            do { try run(); results.append(["scenario":name,"status":"passed"]) }
            catch { results.append(["scenario":name,"status":"failed","error":String(describing:error)]) }
        }
        let passed = results.allSatisfy { $0["status"] == "passed" }
        print(String(decoding: try JSONSerialization.data(withJSONObject: ["status":passed ? "passed":"failed", "scenarios":results], options:.prettyPrinted), as:UTF8.self))
        if !passed { exit(1) }
    }
}
