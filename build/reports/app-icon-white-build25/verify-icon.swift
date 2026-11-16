import AppKit

let app = URL(fileURLWithPath: CommandLine.arguments[1])
let output = URL(fileURLWithPath: CommandLine.arguments[2])
let bundle = Bundle(url: app)!
precondition(bundle.object(forInfoDictionaryKey: "CFBundleIconFile") as? String == "AppIcon")
let path = bundle.url(forResource: "AppIcon", withExtension: "icns")!
let resource = NSImage(contentsOf: path)!
let sizes = Set(resource.representations.map(\.pixelsWide))
precondition(Set([16, 32, 64, 128, 256, 512, 1024]).isSubset(of: sizes))
for representation in resource.representations {
    guard let pixels = representation as? NSBitmapImageRep else { continue }
    let corner = pixels.colorAt(x: 0, y: 0)!.usingColorSpace(.sRGB)!
    precondition(corner.alphaComponent == 1 && corner.redComponent > 0.99 && corner.greenComponent > 0.99 && corner.blueComponent > 0.99)
}
let icon = NSWorkspace.shared.icon(forFile: app.path)
let bitmap = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: 256, pixelsHigh: 256,
    bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
    colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
NSGraphicsContext.saveGraphicsState()
NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: bitmap)
icon.draw(in: NSRect(x: 0, y: 0, width: 256, height: 256))
NSGraphicsContext.restoreGraphicsState()
var blue = 0
for y in 0..<256 {
    for x in 0..<256 {
        let color = bitmap.colorAt(x: x, y: y)!.usingColorSpace(.sRGB)!
        if color.alphaComponent > 0.9 && color.blueComponent > 0.9
            && color.redComponent < 0.15 && color.greenComponent > 0.3 && color.greenComponent < 0.65 { blue += 1 }
    }
}
try bitmap.representation(using: .png, properties: [:])!.write(to: output)
let displayed = NSBitmapImageRep(data: try Data(contentsOf: output))!
for (x, y) in [(40,128),(128,40),(216,128),(128,216)] {
    let background = displayed.colorAt(x: x, y: y)!.usingColorSpace(.sRGB)!
    precondition(background.alphaComponent > 0.99 && background.redComponent > 0.98 && background.greenComponent > 0.98 && background.blueComponent > 0.98, "System icon background must remain white")
}
// macOS may scale the circle into its own rounded app-icon background.
precondition(blue > 3000, "System resolved a generic icon instead of the blue logo")
print("PASS: white source and system background, bundle icon, sizes \(sizes.sorted()), system icon blue pixels \(blue)")
