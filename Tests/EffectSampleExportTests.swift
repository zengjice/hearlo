import Foundation

@main
struct EffectSampleExportTests {
    static func require(_ condition: Bool, _ message: String) throws {
        if !condition { throw NSError(domain: message, code: 1) }
    }
    static func main() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("Hearlo-sample-export-test-\(UUID().uuidString)")
        try fm.createDirectory(at: root, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: root) }
        let cache = root.appendingPathComponent("cache")
        try fm.createDirectory(at: cache, withIntermediateDirectories: false)
        let id = UUID().uuidString
        let manifest = try JSONSerialization.data(withJSONObject: ["session_id": id, "status": "complete"])
        try manifest.write(to: cache.appendingPathComponent("manifest.json"))
        let original = Data([0, 1, 2, 3, 255])
        try original.write(to: cache.appendingPathComponent("original.wav"))
        let zip = root.appendingPathComponent("sample.zip")
        let diagnostics = Data("{\"app_build\":\"13\"}".utf8)
        try EffectSampleExport.export(sessionID: id, destination: zip, diagnostics: diagnostics, note: "第5秒漏处理", cache: cache)
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/unzip")
        let extracted = root.appendingPathComponent("extracted")
        process.arguments = ["-q", zip.path, "-d", extracted.path]
        try process.run(); process.waitUntilExit()
        try require(process.terminationStatus == 0, "ZIP must extract")
        let bundle = extracted.appendingPathComponent("Hearlo-effect-sample")
        let savedAudio = try Data(contentsOf: bundle.appendingPathComponent("original.wav"))
        let savedDiagnostics = try Data(contentsOf: bundle.appendingPathComponent("diagnostics.json"))
        let feedback = try JSONSerialization.jsonObject(with: Data(contentsOf: bundle.appendingPathComponent("feedback.json"))) as! [String: Any]
        try require(savedAudio == original && savedDiagnostics == diagnostics && feedback["note"] as? String == "第5秒漏处理",
                    "Export retains audio bytes, diagnostics and real user note")
        let oldZip = try Data(contentsOf: zip)
        var rejected = false
        do { try EffectSampleExport.export(sessionID: UUID().uuidString, destination: zip, diagnostics: diagnostics, note: "", cache: cache) }
        catch { rejected = true }
        let retainedZip = try Data(contentsOf: zip)
        try require(rejected && oldZip == retainedZip, "A stale session must not export or replace a previous package")
        let retainedCache = try Data(contentsOf: cache.appendingPathComponent("original.wav"))
        try require(retainedCache == original, "Export failure retains the cached sample for retry")
        // A rolling export includes every indexed segment, and excludes interrupted/unlisted writes.
        for name in ["segment-000001", "segment-000002", "segment-000003"] {
            let part = cache.appendingPathComponent(name)
            try fm.createDirectory(at: part, withIntermediateDirectories: false)
            try manifest.write(to: part.appendingPathComponent("manifest.json"))
            try original.write(to: part.appendingPathComponent("original.wav"))
        }
        let indexURL = cache.appendingPathComponent("session.json")
        var index: [String: Any] = ["schema": "hearlo-effect-session-v2", "state": "ready", "session_id": id,
            "segments": [["directory": "segment-000001"], ["directory": "segment-000002"]],
            "markers": [["source_cursor": 12345]], "retained_segments": 2]
        try JSONSerialization.data(withJSONObject: index).write(to: indexURL)
        try EffectSampleExport.export(sessionID: id, destination: zip, diagnostics: diagnostics, note: "误压", cache: cache)
        try fm.removeItem(at: extracted)
        let unpack = Process(); unpack.executableURL = URL(fileURLWithPath: "/usr/bin/unzip")
        unpack.arguments = ["-q", zip.path, "-d", extracted.path]; try unpack.run(); unpack.waitUntilExit()
        let first = try Data(contentsOf: bundle.appendingPathComponent("segment-000001/original.wav"))
        let second = try Data(contentsOf: bundle.appendingPathComponent("segment-000002/original.wav"))
        try require(first == original && second == original && !fm.fileExists(atPath: bundle.appendingPathComponent("segment-000003").path),
                    "Multi-segment ZIP preserves all complete indexed chunks and excludes incomplete writes")
        let savedIndex = try JSONSerialization.jsonObject(with: Data(contentsOf: bundle.appendingPathComponent("session.json"))) as! [String: Any]
        try require((savedIndex["markers"] as? [[String: Int]])?.first?["source_cursor"] == 12345, "Human mark survives export")
        for number in 4...11 {
            let part = cache.appendingPathComponent(String(format: "segment-%06d", number))
            try fm.createDirectory(at: part, withIntermediateDirectories: false)
            try manifest.write(to: part.appendingPathComponent("manifest.json"))
            try original.write(to: part.appendingPathComponent("original.wav"))
        }
        index["segments"] = (1...10).map { ["directory": String(format: "segment-%06d", $0)] }
        index["retained_segments"] = 10
        index["mode"] = "continuous"
        try JSONSerialization.data(withJSONObject: index).write(to: indexURL)
        try EffectSampleExport.export(sessionID: id, destination: zip, diagnostics: diagnostics, note: "", cache: cache)
        try fm.removeItem(at: extracted)
        let full = Process(); full.executableURL = URL(fileURLWithPath: "/usr/bin/unzip")
        full.arguments = ["-q", zip.path, "-d", extracted.path]; try full.run(); full.waitUntilExit()
        try require(full.terminationStatus == 0, "Full recording ZIP extracts")
        for number in 1...10 {
            let audio = bundle.appendingPathComponent(String(format: "segment-%06d/original.wav", number))
            let bytes = try Data(contentsOf: audio)
            try require(bytes == original, "Full export preserves every segment beyond the old six-part limit")
        }
        try require(!fm.fileExists(atPath: bundle.appendingPathComponent("segment-000011").path), "Unindexed tail stays excluded")
        index["state"] = "capturing"
        try JSONSerialization.data(withJSONObject: index).write(to: indexURL)
        rejected = false
        do { try EffectSampleExport.export(sessionID: id, destination: zip, diagnostics: diagnostics, note: "", cache: cache) }
        catch { rejected = true }
        try require(rejected, "Active rolling cache must stop before export")
        try EffectSampleExport.export(sessionID: id, destination: root.appendingPathComponent("interrupted.zip"),
                                      diagnostics: diagnostics, note: "", cache: cache, interrupted: true)
        index["state"] = "failed"
        try JSONSerialization.data(withJSONObject: index).write(to: indexURL)
        try EffectSampleExport.export(sessionID: id, destination: root.appendingPathComponent("partial.zip"), diagnostics: diagnostics, note: "", cache: cache)
        try require(fm.fileExists(atPath: zip.path), "A second exported package does not delete the first")
        print("PASS local ZIP, matched session, audio preservation, feedback and retry safety")
    }
}
