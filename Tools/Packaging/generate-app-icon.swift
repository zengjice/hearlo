import AppKit

// Reuse the waveform.circle.fill logo from HearloApp.swift.
// Run: xcrun swift Tools/Packaging/generate-app-icon.swift App/Resources
guard CommandLine.arguments.count == 2 else {
    fatalError("Usage: generate-app-icon.swift <output-directory>")
}
let output = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
let files = FileManager.default
try files.createDirectory(at: output, withIntermediateDirectories: true)
let temporary = files.temporaryDirectory.appendingPathComponent("hearlo-icon-\(UUID().uuidString)")
let iconset = temporary.appendingPathComponent("AppIcon.iconset")
try files.createDirectory(at: iconset, withIntermediateDirectories: true)
defer { try? files.removeItem(at: temporary) }

let blue = NSColor(srgbRed: 0, green: 122.0 / 255, blue: 1, alpha: 1)
for points in [16, 32, 128, 256, 512] {
    for scale in [1, 2] {
        let pixels = points * scale
        let bitmap = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: pixels, pixelsHigh: pixels,
            bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
            colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
        let context = NSGraphicsContext(bitmapImageRep: bitmap)!
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = context
        context.imageInterpolation = .high
        // An opaque white canvas prevents macOS from supplying a gray backdrop.
        NSColor.white.setFill()
        NSRect(x: 0, y: 0, width: pixels, height: pixels).fill()
        let configuration = NSImage.SymbolConfiguration(pointSize: CGFloat(pixels), weight: .regular)
            .applying(NSImage.SymbolConfiguration(paletteColors: [.white, blue]))
        let symbol = NSImage(systemSymbolName: "waveform.circle.fill", accessibilityDescription: nil)!
            .withSymbolConfiguration(configuration)!
        let extent = CGFloat(pixels) * 0.875
        let ratio = extent / max(symbol.size.width, symbol.size.height)
        let size = NSSize(width: symbol.size.width * ratio, height: symbol.size.height * ratio)
        symbol.draw(in: NSRect(x: (CGFloat(pixels) - size.width) / 2,
                               y: (CGFloat(pixels) - size.height) / 2,
                               width: size.width, height: size.height))
        NSGraphicsContext.restoreGraphicsState()
        let png = bitmap.representation(using: .png, properties: [:])!
        let suffix = scale == 2 ? "@2x" : ""
        try png.write(to: iconset.appendingPathComponent("icon_\(points)x\(points)\(suffix).png"))
        if pixels == 1024 { try png.write(to: output.appendingPathComponent("AppIcon.png")) }
    }
}
let iconutil = Process()
iconutil.executableURL = URL(fileURLWithPath: "/usr/bin/iconutil")
iconutil.arguments = ["-c", "icns", "-o", output.appendingPathComponent("AppIcon.icns").path, iconset.path]
try iconutil.run()
iconutil.waitUntilExit()
guard iconutil.terminationStatus == 0 else { fatalError("iconutil failed") }
