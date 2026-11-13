import Foundation

struct EffectSampleState: Decodable, Sendable {
    let state: String
    let sessionID: String?
    let frames: UInt64?
    let error: String?
    let retainedSegments: UInt64?
    let retainedBytes: UInt64?
    let retainedFrames: UInt64?
    let markerCount: UInt64?
    enum CodingKeys: String, CodingKey {
        case state, frames, error
        case sessionID = "session_id", retainedSegments = "retained_segments"
        case retainedBytes = "retained_bytes", markerCount = "marker_count"
        case retainedFrames = "retained_frames"
    }
    var recording: Bool { ["preparing", "capturing", "ending"].contains(state) }
    var inProgress: Bool { recording || state == "saving" }
    var exportable: Bool { ["ready", "failed"].contains(state) && (retainedSegments ?? (state == "ready" ? 1 : 0)) > 0 }

}

enum EffectSampleExport {
    static var cacheDirectory: URL {
        FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("com.gravtice.hearlo/EffectSample", isDirectory: true)
    }

    static func export(sessionID: String, destination: URL, diagnostics: Data, note: String,
                       cache: URL = cacheDirectory, interrupted: Bool = false) throws {
        guard UUID(uuidString: sessionID) != nil else { throw CocoaError(.coderReadCorrupt) }
        let fm = FileManager.default
        let indexURL = cache.appendingPathComponent("session.json")
        let rolling = fm.fileExists(atPath: indexURL.path)
        let metadata = try Data(contentsOf: rolling ? indexURL : cache.appendingPathComponent("manifest.json"))
        guard var manifest = try JSONSerialization.jsonObject(with: metadata) as? [String: Any],
              manifest["session_id"] as? String == sessionID else { throw CocoaError(.fileReadCorruptFile) }
        if rolling {
            guard interrupted || ["ready", "failed"].contains(manifest["state"] as? String ?? "") else { throw CocoaError(.fileReadCorruptFile) }
            if interrupted {
                manifest["state"] = "failed"
                manifest["interrupted_export"] = true
                manifest["export_scope"] = "Only indexed complete chunks; the unfinished tail may be missing."
            }
        } else if manifest["status"] as? String != "complete" { throw CocoaError(.fileReadCorruptFile) }
        let scratch = destination.deletingLastPathComponent()
            .appendingPathComponent(".Hearlo-export-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: scratch, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        defer { try? fm.removeItem(at: scratch) }
        let bundle = scratch.appendingPathComponent("Hearlo-effect-sample", isDirectory: true)
        if rolling {
            // Export only indexed, complete chunks. An interrupted writer may leave an unlisted folder.
            try fm.createDirectory(at: bundle, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
            guard let segments = manifest["segments"] as? [[String: Any]], !segments.isEmpty else { throw CocoaError(.fileReadCorruptFile) }
            try JSONSerialization.data(withJSONObject: manifest, options: [.prettyPrinted, .sortedKeys])
                .write(to: bundle.appendingPathComponent("session.json"))
            for segment in segments {
                guard let name = segment["directory"] as? String, name.hasPrefix("segment-"),
                      !name.contains("/"), !name.contains("..") else { throw CocoaError(.fileReadCorruptFile) }
                let source = cache.appendingPathComponent(name, isDirectory: true)
                let chunk = try JSONSerialization.jsonObject(with: Data(contentsOf: source.appendingPathComponent("manifest.json"))) as? [String: Any]
                guard chunk?["session_id"] as? String == sessionID, chunk?["status"] as? String == "complete" else { throw CocoaError(.fileReadCorruptFile) }
                try fm.copyItem(at: source, to: bundle.appendingPathComponent(name))
            }
        } else { try fm.copyItem(at: cache, to: bundle) }
        try diagnostics.write(to: bundle.appendingPathComponent("diagnostics.json"), options: .atomic)
        let feedback: [String: Any] = ["note": String(note.prefix(4000)), "exported_at": ISO8601DateFormatter().string(from: Date()),
            "app_build": Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String ?? "unknown",
            "os_version": ProcessInfo.processInfo.operatingSystemVersionString,
            "logical_processors": ProcessInfo.processInfo.activeProcessorCount,
            "physical_memory_bytes": ProcessInfo.processInfo.physicalMemory]
        try JSONSerialization.data(withJSONObject: feedback, options: [.prettyPrinted, .sortedKeys])
            .write(to: bundle.appendingPathComponent("feedback.json"), options: .atomic)
        let guide = """
        Hearlo 效果采样（包含所选应用播放的真实语音，请自行决定分享范围）
        session.json：连续录音的分段索引、问题标记、已保存时长；Build18起保留本次录音全部已完成片段，不滚动清除。
        旧版本的evicted_segments表示已删除片段，无法从导出包恢复。空间不足时停止录音并保留已有片段。
        标记时间表示用户听到问题之后点击，不等于填充音边界。导出的包可保存多份，不被下一次录音覆盖。
        original.wav / processed.wav：逐采样对齐的原声与实际弱化后声音，48kHz立体声。
        device-output.wav：重采样、声道混合后送往设备的数字音频，独立时间轴；不是麦克风回录。
        gain.f32：与前两份音频对齐的逐帧实际线性增益（小端Float32），不是目标档位。
        timeline.json：模型请求/返回/候选、播放端接受/过期/拒绝、文件与源时间轴对应；Build21起记录attack_frames48和release_frames48。静音为amplitude曲线和零目标增益，两端各3ms；旧包instant表示无渐变的直接静音。
        控制位编码以manifest的control_encoding和control_encoding_version为准：Build20起revision右移4位，新增mute位，旧包仍按原编码解析。
        manifest.json：模型标识、采样格式、时钟、首尾状态、切换记录、完整性与音频SHA256。
        diagnostics.json：导出时的普通运行诊断；采样时状态请以manifest为准。
        feedback.json：可选问题描述及导出环境。
        模型分数当前未从推理接口导出；零候选不代表确认没有填充音。
        未测物理端到端延迟；中断或容量不足须看stop_reason/overflow，不能当成完整连续样本。
        """
        try Data(guide.utf8).write(to: bundle.appendingPathComponent("说明.txt"))
        let zip = scratch.appendingPathComponent("sample.zip")
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/ditto")
        process.arguments = ["-c", "-k", "--keepParent", "--noextattr", bundle.path, zip.path]
        process.standardOutput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        try process.run(); process.waitUntilExit()
        guard process.terminationStatus == 0 else { throw CocoaError(.fileWriteUnknown) }
        if fm.fileExists(atPath: destination.path) {
            _ = try fm.replaceItemAt(destination, withItemAt: zip)
        } else {
            try fm.moveItem(at: zip, to: destination)
        }
    }
}
