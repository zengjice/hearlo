import Foundation

@main
struct RouteSettingsTests {
    static func main() throws {
        let args = CommandLine.arguments
        if args.count == 6 && args[1] == "--write" {
            guard args[5] == "0" || args[5] == "1" else { fatalError("Expected 0 or 1") }
            try SavedRoute(application: args[3], outputUID: args[4], routingEnabled: args[5] == "1")
                .save(to: URL(fileURLWithPath: args[2]))
            return
        }
        precondition(args.count == 1)
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("route.json")
        let enabled = SavedRoute(application: "/Applications/Fixture.app", outputUID: "test-output", routingEnabled: true)
        precondition(enabled.strength == .mute && enabled.model == .qwen)
        try enabled.save(to: url)
        let first = try JSONDecoder().decode(SavedRoute.self, from: Data(contentsOf: url))
        precondition(first == enabled)
        let stopped = SavedRoute(application: enabled.application, outputUID: enabled.outputUID, routingEnabled: false)
        try stopped.save(to: url)
        let second = try JSONDecoder().decode(SavedRoute.self, from: Data(contentsOf: url))
        precondition(second == stopped)
        let strong = SavedRoute(application: enabled.application, outputUID: enabled.outputUID,
            routingEnabled: false, strength: .strong)
        try strong.save(to: url)
        let decodedStrong = try JSONDecoder().decode(SavedRoute.self, from: Data(contentsOf: url))
        precondition(decodedStrong == strong)
        let mute = SavedRoute(application: enabled.application, outputUID: enabled.outputUID,
            routingEnabled: true, strength: .mute, model: .qwen)
        try mute.save(to: url)
        let restoredMute = try JSONDecoder().decode(SavedRoute.self, from: Data(contentsOf: url))
        precondition(restoredMute == mute)
        let legacy = Data(#"{"schemaVersion":1,"application":"/Applications/Fixture.app","outputUID":"test-output","routingEnabled":false}"#.utf8)
        let decodedLegacy = try JSONDecoder().decode(SavedRoute.self, from: legacy)
        precondition(decodedLegacy.strength == nil,
            "Old stopped routes remain readable without inventing a stored depth")
        let dual = SavedRoute(application: enabled.application, outputUID: enabled.outputUID,
            routingEnabled: true, strength: .gentle, model: .qwen)
        try dual.save(to: url)
        let restored = try JSONDecoder().decode(SavedRoute.self, from: Data(contentsOf: url))
        precondition(restored.model == .qwen && decodedLegacy.model == nil)
        var rejected = false
        do { try enabled.save(to: url.appendingPathComponent("invalid.json")) }
        catch { rejected = true }
        precondition(rejected, "Persistence errors must be reported")
    }
}
