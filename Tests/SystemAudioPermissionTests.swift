import Darwin
import Foundation

struct TestFailure: Error { let message: String }
func require(_ value: Bool, _ message: String) throws {
    if !value { throw TestFailure(message: message) }
}

@MainActor
struct PermissionFixture {
    let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    let suite = "com.gravtice.hearlo.permission-tests.\(UUID().uuidString)"
    let defaults: UserDefaults
    var helper: URL { directory.appendingPathComponent("helper") }
    var pidFile: URL { directory.appendingPathComponent("pid") }

    init(script: String, setup: String = "") throws {
        defaults = UserDefaults(suiteName: suite)!
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try "#!/bin/sh\n\(setup)\necho $$ > '\(pidFile.path).tmp'\n/bin/mv '\(pidFile.path).tmp' '\(pidFile.path)'\n\(script)\n".write(to: helper, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: helper.path)
    }
    func clean() {
        defaults.removePersistentDomain(forName: suite)
        try? FileManager.default.removeItem(at: directory)
    }
    func pid() throws -> pid_t { pid_t(try String(contentsOf: pidFile, encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines))! }
    func model(timeout: Duration = .seconds(10)) -> SystemAudioPermission {
        SystemAudioPermission(helperURL: helper, timeout: timeout, cancellationGrace: .milliseconds(100), defaults: defaults)
    }
}

@MainActor
func waitUntil(_ condition: () -> Bool) async throws {
    let end = ContinuousClock.now + .seconds(5)
    while !condition() {
        try require(ContinuousClock.now < end, "Condition did not complete within five seconds")
        try await Task.sleep(for: .milliseconds(10))
    }
}

@main @MainActor
struct SystemAudioPermissionTests {
    static func main() async throws {
        if CommandLine.arguments.count == 3 && CommandLine.arguments[1] == "--check-saved-request" {
            let defaults = UserDefaults(suiteName: CommandLine.arguments[2])!
            let model = SystemAudioPermission(helperURL: URL(fileURLWithPath: "/missing-permission-helper"), defaults: defaults)
            try require(model.hasCompletedRequest && !model.isBusy, "A new process must remember setup without starting a helper")
            return
        }
        let tests: [(String, @MainActor () async throws -> Void)] = [
            ("new_setup_does_not_start_a_helper", {
                let f = try PermissionFixture(script: "exit 0"); defer { f.clean() }
                let m = f.model()
                try require(m.state == .idle && !m.hasCompletedRequest && !m.isBusy, "A fresh setup must remain idle")
                try require(!FileManager.default.fileExists(atPath: f.pidFile.path), "Initialization must not request permission")
            }),
            ("finished_is_an_attempt_not_an_authorization_claim", {
                let f = try PermissionFixture(script: "test \"$1\" = --request"); defer { f.clean() }
                let m = f.model(); m.request()
                try await waitUntil { !m.isBusy }
                try require(m.state == .finished && m.hasCompletedRequest, "The explicit request should finish")
                try require(m.message.contains("请确认") && !m.message.contains("已获授权"), "Do not claim permission was granted")
            }),
            ("completed_setup_survives_a_new_process", {
                let f = try PermissionFixture(script: "exit 0"); defer { f.clean() }
                let m = f.model(); m.request()
                try await waitUntil { !m.isBusy }
                try require(m.hasCompletedRequest && f.model().hasCompletedRequest, "A new state object must retain the completed step")
                try FileManager.default.removeItem(at: f.helper)
                try require(f.defaults.synchronize(), "Flush the isolated test domain before reading in another process")
                let child = Process()
                child.executableURL = URL(fileURLWithPath: CommandLine.arguments[0])
                child.arguments = ["--check-saved-request", f.suite]
                try child.run()
                try await waitUntil { !child.isRunning }
                try require(child.terminationStatus == 0, "The request step must survive process restart")
            }),
            ("explicit_retry_clears_previous_completion", {
                let f = try PermissionFixture(script: "exit 0"); defer { f.clean() }
                let m = f.model(); m.request()
                try await waitUntil { !m.isBusy }
                try require(m.hasCompletedRequest, "Initial setup must finish")
                try "#!/bin/sh\nexec /bin/sleep 30\n".write(to: f.helper, atomically: false, encoding: .utf8)
                m.request()
                try require(!f.model().hasCompletedRequest, "An in-progress retry must clear the old persisted step")
                m.cancel(); try await waitUntil { !m.isBusy }
                try require(!f.model().hasCompletedRequest, "Cancelling retry must not restore old completion")
            }),
            ("completion_is_scoped_to_the_settings_domain", {
                let first = try PermissionFixture(script: "exit 0"); defer { first.clean() }
                let second = try PermissionFixture(script: "exit 0"); defer { second.clean() }
                let m = first.model(); m.request()
                try await waitUntil { !m.isBusy }
                try require(first.model().hasCompletedRequest && !second.model().hasCompletedRequest,
                    "Another settings domain must complete its own setup")
            }),
            ("failed_and_missing_helpers_do_not_complete_setup", {
                let f = try PermissionFixture(script: "exit 1"); defer { f.clean() }
                let m = f.model(); m.request()
                try await waitUntil { !m.isBusy }
                try require(m.state == .failed && !m.hasCompletedRequest, "Nonzero exit must fail")
                try require(!f.model().hasCompletedRequest, "Failure must not persist completion")
                try FileManager.default.removeItem(at: f.helper)
                m.request()
                try require(m.state == .failed && !m.isBusy, "A missing helper must fail without waiting")
                try require(!f.model().hasCompletedRequest, "Launch failure must not persist completion")
            }),
            ("duplicate_request_then_cancel_and_retry", {
                let f = try PermissionFixture(script: "exec /bin/sleep 30"); defer { f.clean() }
                let m = f.model(); m.request()
                try await waitUntil { FileManager.default.fileExists(atPath: f.pidFile.path) }
                let pid = try f.pid()
                m.request(); m.cancel(); m.request()
                try require(m.state == .cancelling, "A helper must exit before retry is allowed")
                try await waitUntil { !m.isBusy }
                try require(m.state == .cancelled && kill(pid, 0) != 0, "Cancelled helper must be gone")
                try "#!/bin/sh\nexit 0\n".write(to: f.helper, atomically: false, encoding: .utf8)
                m.request(); try await waitUntil { !m.isBusy }
                try require(m.hasCompletedRequest, "A later request can complete independently")
            }),
            ("ignored_termination_is_killed_after_grace", {
                let f = try PermissionFixture(script: "exec /bin/sleep 30", setup: "trap '' TERM"); defer { f.clean() }
                let m = f.model(); m.request()
                try await waitUntil { FileManager.default.fileExists(atPath: f.pidFile.path) }
                let pid = try f.pid(); m.cancel()
                try await waitUntil { !m.isBusy }
                try require(m.state == .cancelled && kill(pid, 0) != 0, "Unresponsive helper must not survive cancellation")
            }),
            ("timeout_never_reports_success", {
                let f = try PermissionFixture(script: "exec /bin/sleep 30"); defer { f.clean() }
                let m = f.model(timeout: .milliseconds(150)); m.request()
                try await waitUntil { !m.isBusy }
                try require(m.state == .timedOut && !m.hasCompletedRequest, "Authorization wait must be bounded separately from audio startup")
                try require(!f.model().hasCompletedRequest, "Timeout must not persist completion")
                // The timeout may terminate the child before its first instruction.
                // A terminal state is published only after Process reports exit.
                if FileManager.default.fileExists(atPath: f.pidFile.path) {
                    try require(try kill(f.pid(), 0) != 0, "Timed out helper must be gone")
                }
            }),
            ("immediate_cancel_cannot_be_overridden_by_success", {
                let f = try PermissionFixture(script: "exit 0"); defer { f.clean() }
                let m = f.model(); m.request(); m.cancel()
                try await waitUntil { !m.isBusy }
                try require(m.state == .cancelled && !m.hasCompletedRequest, "A late success must not undo cancellation")
                try require(!f.model().hasCompletedRequest, "Late success must not persist a cancelled request")
            }),
            ("owner_release_ends_the_helper", {
                let f = try PermissionFixture(script: "exec /bin/sleep 30"); defer { f.clean() }
                var m: SystemAudioPermission? = f.model(); m?.request()
                try await waitUntil { FileManager.default.fileExists(atPath: f.pidFile.path) }
                let pid = try f.pid(); m = nil
                try await waitUntil { kill(pid, 0) != 0 }
            })
        ]
        for (name, test) in tests {
            do { try await test(); print("PASS \(name)") }
            catch { print("FAIL \(name): \(error)"); exit(1) }
        }
    }
}
