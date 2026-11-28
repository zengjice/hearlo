import AVFoundation
import Foundation

let player = try AVAudioPlayer(contentsOf: URL(fileURLWithPath: CommandLine.arguments[1]))
player.volume = 0
player.numberOfLoops = -1
precondition(player.play())
RunLoop.current.run(until: Date(timeIntervalSinceNow: 8))
