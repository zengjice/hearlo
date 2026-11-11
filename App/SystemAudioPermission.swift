import Darwin
import Foundation
import Observation

@Observable @MainActor
final class SystemAudioPermission {
    enum State { case idle, requesting, cancelling, finished, cancelled, timedOut, failed }
    private static let completedRequestKey = "systemAudioPermissionRequestCompleted"
    private(set) var state: State = .idle
    @ObservationIgnored private let defaults: UserDefaults
    @ObservationIgnored private let helperURL: URL
    @ObservationIgnored private let timeout: Duration
    @ObservationIgnored private let cancellationGrace: Duration
    @ObservationIgnored private var process: Process?
    @ObservationIgnored private var deadline: Task<Void, Never>?
    @ObservationIgnored private var cancellation: Task<Void, Never>?
    @ObservationIgnored private var stoppedState: State?

    init(helperURL: URL = Bundle.main.bundleURL.appendingPathComponent("Contents/Helpers/HearloAudioPermission"),
         timeout: Duration = .seconds(90), cancellationGrace: Duration = .seconds(1),
         defaults: UserDefaults = .standard) {
        self.helperURL = helperURL
        self.timeout = timeout
        self.cancellationGrace = cancellationGrace
        self.defaults = defaults
        // This remembers setup completion, not the current macOS authorization.
        if defaults.bool(forKey: Self.completedRequestKey) { state = .finished }
    }

    deinit {
        deadline?.cancel()
        cancellation?.cancel()
        if let process, process.isRunning { kill(process.processIdentifier, SIGKILL) }
    }

    var isBusy: Bool { state == .requesting || state == .cancelling }
    var hasCompletedRequest: Bool { state == .finished }
    var message: String {
        switch state {
        case .idle: return "首次接入前，请先设置系统音频权限。"
        case .requesting: return "请在系统提示中允许 Hearlo 访问系统音频。完成后，再点击接入声音。"
        case .cancelling: return "正在结束权限请求…"
        case .finished: return "已完成权限请求步骤；请确认系统中已允许 Hearlo，再接入声音。"
        case .cancelled: return "已取消等待。系统中的权限设置不受影响。"
        case .timedOut: return "等待权限操作超时。请完成系统授权后重试。"
        case .failed: return "权限请求未完成，请检查系统音频权限后重试。"
        }
    }

    func request() {
        guard !isBusy else { return }
        defaults.removeObject(forKey: Self.completedRequestKey)
        let child = Process()
        child.executableURL = helperURL
        child.arguments = ["--request"]
        child.standardInput = FileHandle.nullDevice
        child.standardOutput = FileHandle.nullDevice
        child.standardError = FileHandle.nullDevice
        child.terminationHandler = { [weak self] child in
            Task { @MainActor in self?.completed(child) }
        }
        process = child
        stoppedState = nil
        state = .requesting
        do {
            try child.run()
            deadline = Task { [weak self] in
                guard let timeout = self?.timeout else { return }
                do { try await Task.sleep(for: timeout) } catch { return }
                self?.stop(as: .timedOut)
            }
        } catch {
            process = nil
            state = .failed
        }
    }

    func cancel() { stop(as: .cancelled) }

    private func stop(as result: State) {
        guard state == .requesting, let child = process else { return }
        deadline?.cancel()
        stoppedState = result
        state = .cancelling
        if child.isRunning { child.terminate() }
        cancellation = Task { [weak self, weak child] in
            guard let grace = self?.cancellationGrace else { return }
            do { try await Task.sleep(for: grace) } catch { return }
            guard let self, let child, self.process === child, child.isRunning else { return }
            kill(child.processIdentifier, SIGKILL)
        }
    }

    private func completed(_ child: Process) {
        guard process === child else { return }
        deadline?.cancel()
        cancellation?.cancel()
        process = nil
        state = stoppedState ?? (child.terminationReason == .exit && child.terminationStatus == 0 ? .finished : .failed)
        stoppedState = nil
        if state == .finished { defaults.set(true, forKey: Self.completedRequestKey) }
    }
}
