import CoreFoundation
import Foundation

struct ProcessingHealth {
    let code: String
    let title: String
    let detail: String
    var attention = false
    var inferenceObserved = false

    var json: [String: Any] {
        ["code": code, "title": title, "detail": detail, "needs_attention": attention,
         "inference_observed": inferenceObserved, "scope": "current_route_and_configuration",
         "quality_verified": false]
    }
}

struct DiagnosticSnapshot {
    let capturedAt: Date
    private let capturedAtContinuousUs: UInt64
    private let snapshotContinuousUs: UInt64?
    private let fields: [String: Any]

    private static func continuousMicroseconds() -> UInt64 { clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) / 1000 }

    init(data: Data, capturedAt: Date = Date()) throws {
        let value = try JSONSerialization.jsonObject(with: data)
        guard let state = value as? [String: Any] else {
            throw CocoaError(.coderReadCorrupt)
        }
        self.capturedAt = capturedAt
        capturedAtContinuousUs = Self.continuousMicroseconds()
        snapshotContinuousUs = Self.counts(state, keys: ["snapshot_continuous_us"])["snapshot_continuous_us"] as? UInt64
        var result = Self.flags(state, keys: ["processing_requested", "waiting_for_source", "has_audio", "switching"])
        result["phase"] = Self.choice(state["phase"], allowed: ["stopped", "restoring", "starting", "waiting_for_source", "running", "stopping", "reconnecting", "failed"])
        result["recovery"] = Self.choice(state["recovery"], allowed: ["idle", "waiting", "retrying", "exhausted"])
        result["processing_model"] = Self.choice(state["processing_model"], allowed: ["light", "qwen-metal"])
        if let strength = state["processing_strength"] {
            result["processing_strength"] = Self.choice(strength, allowed: ["gentle", "strong", "mute"])
        }
        result["has_error"] = Self.hasError(state["error"])
        result.merge(Self.failure(state["error"])) { _, new in new }
        result.merge(Self.counts(state, keys: ["retry_attempts", "probe_age_us", "controller_timeout_count",
                                               "idle_recovery_attempts"])) { _, new in new }
        result["resources"] = Self.resources(state["resources"])
        if let sample = state["effect_sample"] as? [String: Any] {
            var status = Self.counts(sample, keys: ["frames", "retained_frames", "retained_segments", "retained_bytes", "cache_limit_bytes", "minimum_free_bytes", "evicted_segments", "marker_count", "segment_seconds"])
            status["state"] = Self.choice(sample["state"], allowed: ["preparing", "capturing", "ending", "saving", "ready", "failed"])
            status["scope"] = "status_only_no_audio_exported"
            result["effect_sample_status"] = status
        }
        if let failure = state["failure_progress"] as? [String: Any] {
            var fields = Self.counts(failure, keys: ["snapshot_age_us", "stream_epoch", "frames"])
            fields.merge(Self.flags(failure, keys: ["progressed"])) { _, new in new }
            fields["snapshot_event"] = Self.choice(failure["snapshot_event"], allowed: ["none", "source_observed", "route_prepared", "progress", "finished"])
            fields["watchdog_phase"] = Self.choice(failure["watchdog_phase"], allowed: ["waiting_for_source", "preparing", "activating", "running", "stopping"])
            fields["scope"] = "supervisor_receive_clock_at_failure"
            result["failure_progress"] = fields
        }
        if let stage = state["control_stage"] as? [String: Any] {
            var fields = Self.counts(stage, keys: ["stream_epoch"])
            fields["stage"] = Self.choice(stage["stage"], allowed: ["app_discovery", "tap_update", "idle"])
            result["control_stage"] = fields
        }
        if let probe = state["probe"] as? [String: Any] {
            var metrics = Self.counts(probe, keys: ["callbacks", "frames", "layout_errors", "stream_epoch", "nonzero_input_frames", "nonzero_output_frames",
                "source_input_streams", "disabled_physical_input_streams", "source_scan_pending_ms"])
            metrics["resources"] = Self.resources(probe["resources"])
            metrics["event"] = Self.choice(probe["event"], allowed: ["source_observed", "route_prepared", "started", "progress", "finished", "stopped", "error"])
            if let source = probe["source_activity"] as? [String: Any] {
                var activity = Self.counts(source, keys: ["selected_processes", "playing_processes", "observation_age_us",
                                                          "unresolved_processes", "unresolved_playing_processes"])
                if state["snapshot_uptime_us"] != nil && snapshotContinuousUs == nil {
                    // An older running Bridge cannot account for time spent asleep.
                    activity.removeValue(forKey: "observation_age_us")
                }
                activity["state"] = Self.choice(source["state"], allowed: ["idle", "playing", "unknown"])
                metrics["source_activity"] = activity
            }
            if let playback = probe["playback"] as? [String: Any] {
                var output = Self.counts(playback, keys: ["captured_frames", "normalized_frames", "generated_frames", "played_frames", "fault",
                    "device_sample_rate", "dsp_sample_rate", "output_channels", "callback_frames"])
                if let gain = playback["applied_gain"] as? [String: Any] {
                    var values = Self.counts(gain, keys: ["revision", "frames", "signal_frames", "attenuated_frames", "deep_frames", "accepted_spans", "expired_spans"])
                    values["scope"] = "current_revision_nonzero_source_after_gain_before_device_queue"
                    output["applied_gain"] = values
                }
                if let detection = playback["detection"] as? [String: Any] {
                    output["detection"] = Self.counts(detection, keys: ["accepted", "expired", "rejected", "dropped",
                        "stale_stream", "stale_config", "invalid"])
                }
                if let worker = playback["worker"] as? [String: Any] {
                    var scheduling = Self.counts(worker, keys: ["joins", "leaves", "intervals", "finishes", "late_intervals",
                        "render_delay_us", "render_margin_min_us", "render_work_max_us"])
                    scheduling.merge(Self.flags(worker, keys: ["workgroup_enabled"])) { _, new in new }
                    for key in ["realtime_status", "workgroup_status"] {
                        if let number = Self.number(worker[key]), let code = Int32(number.stringValue) { scheduling[key] = code }
                    }
                    output["worker"] = scheduling
                }
                metrics["playback"] = output
            }
            if let analysis = probe["analysis"] as? [String: Any] {
                var input = Self.counts(analysis, keys: ["offered_frames", "queued_frames", "dropped_frames", "skipped_frames", "processed_frames", "samples", "segments", "mapped_chunks", "mapping_errors"])
                input.merge(Self.flags(analysis, keys: ["enabled"])) { _, new in new }
                if let detector = analysis["detector"] as? [String: Any] {
                    var model = Self.counts(detector, keys: ["requests", "completed", "submitted_spans", "unmapped_spans", "failures", "backpressure_pauses", "backpressure_recoveries", "backpressure_aborts", "silence_pauses", "silence_resumes"])
                    model["resources"] = Self.resources(detector["resources"])
                    model["applied_model"] = Self.choice(detector["applied_model"], allowed: ["light", "qwen-metal"])
                    model["state"] = Self.choice(detector["state"], allowed: ["disabled", "configuring", "ready", "failed", "warming", "idle"])
                    model["has_error"] = Self.hasError(detector["error"])
                    model.merge(Self.counts(detector, keys: ["applied_control_revision"])) { _, new in new }
                    if let strength = detector["applied_strength"] {
                        model["applied_strength"] = Self.choice(strength, allowed: ["gentle", "strong", "mute"])
                    }
                    if let backlog = detector["last_backlog"] as? [String: Any] {
                        var failure = Self.counts(backlog, keys: ["failure_count", "pending_blocks", "poll_gap_us", "previous_wait_us", "requests", "completed", "pending_requests"])
                        failure.merge(Self.flags(backlog, keys: ["waited_for_detector", "client_ready"])) { _, new in new }
                        model["last_backlog"] = failure
                    }
                    if let timing = detector["request_timing"] as? [String: Any] {
                        var requests = Self.counts(timing, keys: ["submitted", "succeeded", "failed", "timed_out", "cancelled", "pending", "success_total_us", "success_maximum_us"])
                        requests["model"] = Self.choice(timing["model"], allowed: ["light", "qwen-metal"])
                        requests["backend"] = Self.choice(timing["backend"], allowed: ["loading", "unavailable", "onnx-cpu", "ggml-metal-f32"])
                        if let current = timing["configuration"] as? [String: Any] {
                            var configuration = Self.counts(current, keys: ["revision", "submitted", "succeeded", "failed", "timed_out", "cancelled", "success_total_us", "success_maximum_us"])
                            configuration["scope"] = Self.choice(current["scope"], allowed: ["current_configuration_only"])
                            let bounds: [UInt64] = [1000, 2000, 5000, 10000, 20000, 50000, 100000]
                            if Self.counterArray(current["success_upper_bounds_us"], count: 7) == bounds,
                               let buckets = Self.counterArray(current["success_buckets"], count: 8) {
                                configuration["success_upper_bounds_us"] = bounds
                                configuration["success_buckets"] = buckets
                            }
                            requests["configuration"] = configuration
                        }
                        requests["scope"] = Self.choice(timing["scope"], allowed: ["submit_to_validated_reply"])
                        if let failure = timing["last_failure"] as? [String: Any] {
                            var value = Self.counts(failure, keys: ["request_id", "elapsed_us", "callback_arrival_us",
                                "callback_mailbox_wait_us", "processing_wall_us", "processing_cpu_us"])
                            value.merge(Self.flags(failure, keys: ["callback_observed", "service_timing_valid"])) { _, new in new }
                            value["outcome"] = Self.choice(failure["outcome"], allowed: ["failed", "timed_out"])
                            value["origin"] = Self.choice(failure["origin"], allowed: ["none", "poll", "reply", "request", "connection"])
                            requests["last_failure"] = value
                        }
                        let bounds: [UInt64] = [1000, 2000, 5000, 10000, 20000, 50000, 100000]
                        if Self.counterArray(timing["success_upper_bounds_us"], count: 7) == bounds,
                           let buckets = Self.counterArray(timing["success_buckets"], count: 8) {
                            requests["success_upper_bounds_us"] = bounds
                            requests["success_buckets"] = buckets
                        }
                        if let breakdown = timing["breakdown"] as? [String: Any] {
                            var detail = Self.counts(breakdown, keys: ["timed_replies", "invalid_service_timings", "consumed_replies", "discarded_replies", "pending_replies"])
                            detail["scope"] = Self.choice(breakdown["scope"], allowed: ["process_call_and_client_mailbox"])
                            for key in ["last", "slowest_reply", "slowest_consumer"] {
                                if let timing = breakdown[key] as? [String: Any] {
                                    var reply = Self.counts(timing, keys: ["request_id", "round_trip_us", "processing_wall_us", "processing_cpu_us", "outside_processing_us", "consumer_wait_us"])
                                    reply.merge(Self.flags(timing, keys: ["service_timing_valid"])) { _, new in new }
                                    reply["reply_state"] = Self.choice(timing["reply_state"], allowed: ["none", "pending", "consumed", "discarded"])
                                    detail[key] = reply
                                }
                            }
                            requests["breakdown"] = detail
                        }
                        model["request_timing"] = requests
                    }
                    input["detector"] = model
                }
                metrics["analysis"] = input
            }
            result["probe"] = metrics
        }
        fields = result
    }

    var healthAtCapture: ProcessingHealth {
        processingHealth(at: capturedAt, continuousUs: capturedAtContinuousUs)
    }

    private func snapshotAge(at now: Date, continuousUs: UInt64) -> TimeInterval? {
        guard let snapshotContinuousUs else { return max(0, now.timeIntervalSince(capturedAt)) }
        guard snapshotContinuousUs > 0, continuousUs >= snapshotContinuousUs else { return nil }
        return Double(continuousUs - snapshotContinuousUs) / 1e6
    }

    func processingHealth(at now: Date = Date(), continuousUs: UInt64? = nil) -> ProcessingHealth {
        func count(_ values: [String: Any], _ key: String) -> UInt64 { (values[key] as? NSNumber)?.uint64Value ?? 0 }
        let phase = fields["phase"] as? String
        if phase == "failed" {
            return ProcessingHealth(code: "route_failed", title: "自检：接入失败，未处理声音",
                detail: "请按设备提示恢复接入；历史模型统计不代表当前正在处理。", attention: true)
        }
        if phase == "waiting_for_source" {
            let probe = fields["probe"] as? [String: Any] ?? [:]
            if count(probe, "source_scan_pending_ms") >= 1000 {
                return ProcessingHealth(code: "source_check_pending", title: "正在确认应用播放状态",
                    detail: "系统音源查询仍在进行，应用声音保持原声。")
            }
            return ProcessingHealth(code: "waiting_for_source", title: "等待应用播放",
                detail: "应用恢复播放后会自动接入。")
        }
        guard phase == "running", fields["switching"] as? Bool != true else {
            return ProcessingHealth(code: "not_running", title: "自检：尚未进入处理", detail: "接入成功并收到应用声音后，自动检查识别和弱化是否生效。")
        }
        guard let snapshotAge = snapshotAge(at: now, continuousUs: continuousUs ?? Self.continuousMicroseconds()),
              let probe = fields["probe"] as? [String: Any], let age = fields["probe_age_us"] as? NSNumber,
              ["started", "progress"].contains(probe["event"] as? String ?? ""),
              age.doubleValue / 1e6 + snapshotAge <= 2.5 else {
            return ProcessingHealth(code: "stale_snapshot", title: "自检：运行数据已过期", detail: "无法确认当前是否在处理声音。请重新接入并导出诊断。", attention: true)
        }
        guard fields["processing_requested"] as? Bool == true else {
            return ProcessingHealth(code: "bypassed", title: "自检：原声模式", detail: "处理已关闭，当前不会主动弱化填充音。")
        }
        let analysis = probe["analysis"] as? [String: Any] ?? [:]
        let detector = analysis["detector"] as? [String: Any] ?? [:]
        switch detector["state"] as? String {
        case "failed": return ProcessingHealth(code: "model_failed", title: "自检：模型处理失败", detail: "当前保持原声，请重新尝试处理或导出诊断。", attention: true)
        case "configuring": return ProcessingHealth(code: "loading", title: "自检：模型正在加载", detail: "加载完成前保持原声，千问首次加载可能需要数十秒。")
        default: break
        }
        if let source = probe["source_activity"] as? [String: Any], source["state"] as? String == "idle",
           let sourceAge = source["observation_age_us"] as? NSNumber,
           (sourceAge.doubleValue + age.doubleValue) / 1e6 + snapshotAge <= 0.4,
           source["playing_processes"] as? UInt64 == 0 {
            return ProcessingHealth(code: "source_idle", title: "等待应用播放",
                detail: "所选应用当前未播放声音。开始播放后会自动继续处理。")
        }
        guard fields["has_audio"] as? Bool == true, fields["waiting_for_source"] as? Bool != true,
              count(probe, "nonzero_input_frames") > 0 else {
            return ProcessingHealth(code: "no_audio", title: "自检：尚未收到应用声音", detail: "如果你能听到声音，请确认正在播放的应用与 Hearlo 接入的应用一致。", attention: true)
        }
        guard detector["state"] as? String == "ready" else {
            return ProcessingHealth(code: "warming", title: "自检：有声音，正在准备识别", detail: "恢复处理前保持原声。")
        }
        let timing = detector["request_timing"] as? [String: Any] ?? [:]
        let config = timing["configuration"] as? [String: Any] ?? [:]
        let model = fields["processing_model"] as? String
        let expectedBackend = model == "qwen-metal" ? "ggml-metal-f32" : "onnx-cpu"
        let revision = count(detector, "applied_control_revision")
        guard ["light", "qwen-metal"].contains(model ?? ""), revision > 0,
              detector["applied_model"] as? String == model,
              detector["applied_strength"] as? String == fields["processing_strength"] as? String,
              timing["backend"] as? String == expectedBackend, timing["model"] as? String == model,
              count(config, "revision") == revision else {
            return ProcessingHealth(code: "configuration_pending", title: "自检：等待处理配置确认", detail: "尚不能确认所选模型和强度已经生效。")
        }
        guard count(config, "succeeded") > 0 else {
            return ProcessingHealth(code: "no_inference", title: "自检：有声音，尚无识别结果", detail: "模型尚未完成当前配置下的推理，请稍候；持续如此请导出诊断。", attention: true)
        }
        let playback = probe["playback"] as? [String: Any] ?? [:]
        let gain = playback["applied_gain"] as? [String: Any] ?? [:]
        guard count(gain, "revision") == revision, count(playback, "dsp_sample_rate") == 48000 else {
            return ProcessingHealth(code: "gain_pending", title: "自检：模型已运行，等待弱化统计", detail: "当前还不能确认声音被实际弱化。", inferenceObserved: true)
        }
        let deep = count(gain, "deep_frames")
        if deep > 0 {
            let duration = String(format: "%.2f", Double(deep) / 48000)
            return ProcessingHealth(code: "attenuation_observed", title: "自检：本次已实际弱化 \(duration) 秒音频",
                detail: "统计当前配置下非静音片段达到 6 dB 弱化的时长；是否命中填充音仍需听感确认。", inferenceObserved: true)
        }
        if count(gain, "expired_spans") > 0 {
            return ProcessingHealth(code: "decisions_late", title: "自检：有识别结果过期，尚无明显弱化",
                detail: "部分结果返回时对应声音已播放。请导出诊断，以检查该设备上的实际处理耗时。", attention: true, inferenceObserved: true)
        }
        if count(gain, "accepted_spans") > 0 {
            return ProcessingHealth(code: "weakening_not_observed", title: "自检：已收到指令，尚无明显弱化",
                detail: "短区间、静音或淡变可能使实际弱化很小；若填充音仍明显，请导出诊断。", attention: true, inferenceObserved: true)
        }
        return ProcessingHealth(code: "no_decisions", title: "自检：模型正在识别，本次尚未触发弱化",
            detail: "强力只增加命中后的弱化幅度。如果明显的“呃、额”仍未处理，请导出诊断。", inferenceObserved: true)
    }

    private static func choice(_ value: Any?, allowed: Set<String>) -> String {
        guard let string = value as? String, allowed.contains(string) else { return "unknown" }
        return string
    }

    private static func hasError(_ value: Any?) -> Bool {
        guard let value, !(value is NSNull) else { return false }
        return (value as? String)?.isEmpty != true
    }

    private static func failure(_ value: Any?) -> [String: Any] {
        guard hasError(value) else { return ["error_reason": "none"] }
        guard let message = value as? String else { return ["error_reason": "unknown"] }
        let callbackPrefix = "Unsupported output callback frames: "
        if message.hasPrefix(callbackPrefix) {
            let parts = message.dropFirst(callbackPrefix.count).components(separatedBy: " at ")
            if parts.count == 2, let frames = UInt32(parts[0]), String(frames) == parts[0],
               let rate = UInt32(parts[1]), rate > 0, rate <= 768000, String(rate) == parts[1] {
                return ["error_reason":"unsupported_output_buffer", "observed_callback_frames":frames, "observed_sample_rate_hz":rate]
            }
            return ["error_reason":"unsupported_output_buffer"]
        }
        let ratePrefix = "Unsupported audio sample rate: "
        if message.hasPrefix(ratePrefix) {
            let raw = message.dropFirst(ratePrefix.count)
            if raw.count <= 20, raw.allSatisfy({ $0.isASCII && ($0.isNumber || $0 == ".") }),
               let rate = Double(raw), rate.isFinite, rate > 0, rate <= 768000 {
                return ["error_reason": "unsupported_sample_rate", "observed_sample_rate_hz": rate]
            }
            return ["error_reason": "unsupported_sample_rate"]
        }
        let reason: String
        switch message {
        case "Audio callback progress deadline expired": reason = "callback_progress_deadline"
        case "Audio supervisor heartbeat expired": reason = "supervisor_heartbeat_deadline"
        case "Output switch deadline expired": reason = "output_switch_deadline"
        case "Processing control pipe is unavailable": reason = "control_pipe_unavailable"
        case "Audio worker diagnostics are unavailable": reason = "diagnostics_unavailable"
        case "Audio worker event exceeded its size limit": reason = "worker_event_size_limit"
        case "Cannot configure audio worker pipes": reason = "worker_pipe_setup"
        case "Invalid audio callback progress": reason = "invalid_callback_progress"
        case "Audio worker reported an unexpected stream epoch": reason = "unexpected_stream_epoch"
        case "Invalid numeric audio worker event field", "Missing audio worker event name",
             "Unknown audio worker event", "Malformed audio worker event",
             "Invalid audio control stage": reason = "invalid_worker_event"
        case "Audio route prepared in an invalid phase", "Audio route started in an invalid phase",
             "Audio route finished in an invalid phase", "Audio membership changed after stopping",
             "Processing changed outside a running route",
             "Control stage changed outside a running route",
             "Control stage changed after stopping": reason = "invalid_route_phase"
        case "Invalid or excess audio route rebuild": reason = "invalid_route_rebuild"
        case "Route teardown failed; terminating without rebuilding": reason = "route_teardown_failed"
        case "Playback deadline or format changed; route rebuild limit reached": reason = "route_rebuild_limit"
        case "Playback deadline or format changed; stopping route": reason = "playback_deadline_or_format"
        case "Audio probe did not produce a valid continuous callback stream": reason = "invalid_callback_stream"
        case "Target process exited; route stopped": reason = "source_process_exited"
        case "Invalid playback worker period": reason = "invalid_playback_period"
        case "S0 probe requires exactly two channels", "Output requires one or two channels": reason = "unsupported_channel_count"
        case "S0 probe supports 44.1/48kHz device rates": reason = "unsupported_sample_rate"
        case "S0 probe requires Float32 streams at the device sample rate": reason = "unsupported_stream_format"
        case "S0 probe requires an output-only device; duplex stream selection is pending": reason = "unsupported_duplex_output"
        case "Cannot isolate the stereo source from physical inputs": reason = "source_input_layout_unknown"
        case "Physical input streams were not disabled": reason = "physical_input_disable_failed"
        case "S0 output composition must not open physical input streams": reason = "unsupported_aggregate_inputs"
        case "Aggregate input/output sample rates must match": reason = "route_sample_rate_mismatch"
        case "Output sample rate changed while creating the private route": reason = "output_rate_changed_during_setup"
        case "Output route changed during setup": reason = "output_route_changed_during_setup"
        case "Output buffer exceeds the playback worker capacity": reason = "unsupported_output_buffer"
        case "Selected output is no longer available", "Output device is not alive": reason = "output_unavailable"
        case "Target process has not registered an audio output stream": reason = "source_process_not_ready"
        case "Target process exited during route setup": reason = "source_process_exited"
        case "Selected app must be an existing application bundle with an executable": reason = "invalid_source_application"
        case "Process Tap requires macOS 14.2 or later": reason = "unsupported_macos"
        case "Route ownership lock must be an owned regular file": reason = "invalid_route_lock"
        default:
            // Startup errors can contain device UIDs; retain only fixed categories and numeric codes.
            if message.hasPrefix("Audio device is not installed or connected: ") {
                return ["error_reason":"output_unavailable"]
            }
            if message.hasPrefix("Another audio worker owns this route: ") {
                return ["error_reason":"route_in_use"]
            }
            for (action, operation) in audioOperations {
                let prefix = action + ": OSStatus "
                if message.hasPrefix(prefix) {
                    let value = String(message.dropFirst(prefix.count))
                    if let status = Int32(value), status != 0, String(status) == value {
                        return ["error_reason":"core_audio_failure", "audio_operation":operation, "os_status":status]
                    }
                    return ["error_reason":"unknown"]
                }
            }
            let schedulingPrefix = "Playback worker could not establish real-time scheduling/workgroup: "
            if message.hasPrefix(schedulingPrefix) {
                let codes = message.dropFirst(schedulingPrefix.count).split(separator: "/", omittingEmptySubsequences: false)
                if codes.count == 2, let realtime = Int32(codes[0]), let workgroup = Int32(codes[1]),
                   String(realtime) == codes[0], String(workgroup) == codes[1] {
                    return ["error_reason":"playback_scheduling_failure", "realtime_status":realtime, "workgroup_status":workgroup]
                }
                return ["error_reason":"unknown"]
            }
            // Only the controller's exact bounded exit-status format crosses the privacy boundary.
            let prefix = "Audio worker exited unexpectedly ("
            if message.hasPrefix(prefix), message.hasSuffix(")") {
                let value = String(message.dropFirst(prefix.count).dropLast())
                if let status = UInt8(value), String(status) == value {
                    return ["error_reason": "unexpected_worker_exit", "unexpected_exit_status": status]
                }
            }
            reason = "unknown"
        }
        return ["error_reason": reason]
    }

    private static let audioOperations = [
        "Read Core Audio property":"read_property", "Read Core Audio list size":"read_list_size",
        "Read Core Audio list":"read_list", "Read channel layout size":"read_channel_layout_size",
        "Read channel layout":"read_channel_layout", "Find Core Audio identifier":"find_identifier",
        "Read audio process property":"read_process_property", "Find audio process":"find_process",
        "Revalidate app audio process":"revalidate_app_process", "Watch audio format":"watch_format",
        "Create selected process tap":"create_process_tap", "Create private aggregate":"create_aggregate",
        "Configure private aggregate sample rate":"configure_aggregate_rate",
        "Revalidate selected process PID":"revalidate_process_pid",
        "Revalidate selected audio object":"revalidate_audio_object", "Update app tap processes":"update_tap_processes",
        "Create audio callback":"create_callback", "Start audio I/O":"start_io", "Stop audio I/O":"stop_io",
        "Configure source input streams":"configure_source_inputs", "Verify source input streams":"verify_source_inputs"
    ]

    static func routeFailureMessage(_ error: String?) -> String {
        let fields = failure(error)
        switch fields["error_reason"] as? String {
        case "unsupported_sample_rate":
            let rate = (fields["observed_sample_rate_hz"] as? Double).map { String(format: "%.0f Hz", $0) } ?? "不兼容的采样率"
            return "音频设备当前为\(rate)，Hearlo 支持 8/16/24/32/44.1/48 kHz。请尝试将通话麦克风改为 Mac 内置麦克风，或选择内置扬声器重新接入。"
        case "route_sample_rate_mismatch", "output_rate_changed_during_setup":
            return "音频设备的采样率暂不兼容或在接入时改变。请先选择 Mac 内置扬声器重试。"
        case "unsupported_output_buffer":
            if let frames = fields["observed_callback_frames"] as? UInt32,
               let rate = fields["observed_sample_rate_hz"] as? UInt32 {
                let duration = String(format: "%.2f", 1000.0 * Double(frames) / Double(rate))
                return "当前输出回调为\(frames)帧（\(duration)ms），超出支持范围（1–960帧且不超过20ms）。可尝试改用Mac内置麦克风，或选择内置扬声器重新接入。"
            }
            return "当前输出回调大小不受支持，请选择 Mac 内置扬声器重试。"
        case "unsupported_channel_count", "unsupported_stream_format", "unsupported_duplex_output":
            return "当前音频设备的声道或流格式暂不受支持。请先选择 Mac 内置扬声器重试。"
        case "source_input_layout_unknown", "physical_input_disable_failed", "unsupported_aggregate_inputs":
            return "无法单独接入应用声音，已停止接入。请先选择 Mac 内置扬声器重试，并导出诊断信息。"
        case "output_unavailable", "output_route_changed_during_setup":
            return "输出设备未连接或在接入时发生变化。请刷新输出设备并重新选择。"
        case "source_process_not_ready", "source_process_exited":
            return "所选应用尚未提供可采集的声音或已经退出。请打开应用并开始播放后重试。"
        case "invalid_source_application":
            return "所选应用暂不可用，请重新选择已安装的会议应用。"
        case "route_in_use":
            return "另一个 Hearlo 进程正在占用声音接入。请先在旧版中完全退出并停用后台，再重试。"
        case "invalid_route_lock":
            return "声音接入的状态文件不可用，请导出诊断信息。"
        case "unsupported_macos":
            return "声音接入需要 macOS 14.2 或更高版本。"
        case "invalid_playback_period", "playback_scheduling_failure":
            return "音频播放线程未能就绪。请先选择 Mac 内置扬声器重试，并导出诊断信息。"
        case "callback_progress_deadline":
            return "声音回调未按时恢复，接入已停止。请确认应用正在播放后重新接入；若仍失败，请导出诊断信息。"
        case "core_audio_failure":
            let code = fields["os_status"] as? Int32 ?? 0
            if fields["audio_operation"] as? String == "create_process_tap" {
                return "无法创建所选应用的音频采集，请检查 Hearlo 的系统音频权限。错误码：\(code)。"
            }
            return "音频设备操作失败，请确认输出设备已连接，或选择 Mac 内置扬声器重试。错误码：\(code)。"
        default:
            return "声音接入失败，具体原因尚未识别。请导出诊断信息。"
        }
    }

    private static func number(_ value: Any?) -> NSNumber? {
        guard let number = value as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID() else { return nil }
        return number
    }

    private static func counts(_ source: [String: Any], keys: [String]) -> [String: Any] {
        var result: [String: Any] = [:]
        for key in keys {
            if let number = number(source[key]), let count = UInt64(number.stringValue) { result[key] = count }
        }
        return result
    }

    private static func flags(_ source: [String: Any], keys: [String]) -> [String: Any] {
        var result: [String: Any] = [:]
        for key in keys {
            if let number = source[key] as? NSNumber, CFGetTypeID(number) == CFBooleanGetTypeID() { result[key] = number.boolValue }
        }
        return result
    }

    private static func resources(_ value: Any?) -> [String: Any]? {
        guard let source = value as? [String: Any] else { return nil }
        var result = counts(source, keys: ["sample_count", "sample_errors", "observed_wall_us", "observed_cpu_us",
            "interval_wall_us", "interval_cpu_us", "resident_bytes", "sampled_peak_resident_bytes", "sample_age_us"])
        let complete = result.count == 9 && (result["sample_count"] as? UInt64 ?? 0) > 0
        result["available"] = complete && flags(source, keys: ["available"])["available"] as? Bool == true
        return result
    }

    private static func counterArray(_ value: Any?, count: Int) -> [UInt64]? {
        guard let values = value as? [Any], values.count == count else { return nil }
        var result: [UInt64] = []
        for value in values {
            guard let number = number(value), let count = UInt64(number.stringValue) else { return nil }
            result.append(count)
        }
        return result
    }

    static func report(snapshot: Self?, serviceEnabled: Bool, approvalRequired: Bool,
                       now: Date = Date(), bundle: Bundle = .main, uiResources: [String: Any]? = nil,
                       lastActiveSnapshot: Self? = nil, continuousUs: UInt64? = nil) throws -> Data {
        let os = ProcessInfo.processInfo.operatingSystemVersion
        func version(_ key: String) -> String {
            guard let value = bundle.object(forInfoDictionaryKey: key) as? String, !value.isEmpty, value.utf8.count <= 32,
                  value.utf8.allSatisfy({ (48...57).contains($0) || $0 == 46 }) else { return "unknown" }
            return value
        }
        var report: [String: Any] = ["schema_version": 1, "created_at": ISO8601DateFormatter().string(from: now),
            "app_version": version("CFBundleShortVersionString"), "app_build": version("CFBundleVersion"),
            "model_kind": choice(bundle.object(forInfoDictionaryKey: "HearloModelKind"),
                                 allowed: ["legacy-tcn", "raw10", "mfa-linear"]),
            "os_version": "\(os.majorVersion).\(os.minorVersion).\(os.patchVersion)",
            "service_enabled": serviceEnabled, "approval_required": approvalRequired,
            "snapshot_available": snapshot != nil, "metric_scope": "latest_worker_snapshot",
            "physical_latency": "not_measured"]
        report["model_kind_scope"] = "bundled_default_model"
        report["bundled_models"] = bundle.object(forInfoDictionaryKey: "HearloQwenMetal") as? String == "ON" ? ["mfa-linear", "qwen-metal"] : [report["model_kind"] as? String ?? "unknown"]
        report["qwen_metal_bundled"] = (bundle.object(forInfoDictionaryKey: "HearloQwenMetal") as? String == "ON")
        report["resource_scope"] = "per_process_observed_cpu_time_and_sampled_rss"
        report["resource_cpu_percent"] = "100 * interval_cpu_us / interval_wall_us; undefined when interval_wall_us is zero"
        report["resource_memory_scope"] = "sampled RSS per process; shared pages may be counted more than once"
        report["resource_age_scope"] = "add sample_age_us, probe_age_us and snapshot_age_seconds as applicable; worker pipe transit is unmeasured; detector RPC age is conservative"
        report["ui_resources"] = resources(uiResources)
        let continuousUs = continuousUs ?? continuousMicroseconds()
        if let snapshot {
            report["snapshot_age_seconds"] = snapshot.snapshotAge(at: now, continuousUs: continuousUs)
            report["state"] = snapshot.fields
            report["processing_health"] = snapshot.processingHealth(at: now, continuousUs: continuousUs).json
        }
        if let previous = lastActiveSnapshot {
            report["last_active_snapshot"] = ["captured_at": ISO8601DateFormatter().string(from: previous.capturedAt),
                "snapshot_age_seconds": previous.snapshotAge(at: now, continuousUs: continuousUs) ?? 0,
                "scope": "historical_last_observed_inference_this_ui_session", "is_current": false,
                "state": previous.fields, "health_at_capture": previous.healthAtCapture.json]
        }
        return try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
    }
}
