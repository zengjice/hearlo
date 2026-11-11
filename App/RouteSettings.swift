import Foundation

enum ProcessingStrength: String, Codable {
    case gentle, strong, mute
}

enum DetectorModel: String, Codable, CaseIterable, Sendable {
    case light
    case qwen = "qwen-metal"
    var title: String { self == .light ? "轻量" : "千问 GPU（实验）" }
}

struct SavedRoute: Codable, Equatable {
    let schemaVersion: Int
    let application: String
    let outputUID: String
    let routingEnabled: Bool
    let strength: ProcessingStrength?
    let model: DetectorModel?

    init(application: String, outputUID: String, routingEnabled: Bool, strength: ProcessingStrength = .gentle, model: DetectorModel = .light) {
        schemaVersion = 1
        self.application = application
        self.outputUID = outputUID
        self.routingEnabled = routingEnabled
        self.strength = strength
        self.model = model
    }

    static var fileURL: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Hearlo/route.json")
    }

    func save(to url: URL = Self.fileURL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(),
            withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        try JSONEncoder().encode(self).write(to: url, options: .atomic)
    }
}
