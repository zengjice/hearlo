import Foundation
import ServiceManagement

enum TestFailure: Error { case failed(String) }
func require(_ value: Bool, _ message: String) throws {
    if !value { throw TestFailure.failed(message) }
}

@MainActor
final class Fixture {
    var status: SMAppService.Status = .notRegistered
    var registeredStatus: SMAppService.Status = .enabled
    var registrationFails = false
    var removalFails = false
    var removalChangesStatus = true
    var calls: [String] = []
    lazy var item = LoginItem(readStatus: { [unowned self] in self.status }, register: { [unowned self] in
        self.calls.append("register")
        if self.registrationFails { throw TestFailure.failed("register") }
        self.status = self.registeredStatus
    }, unregister: { [unowned self] in
        self.calls.append("unregister")
        if self.removalFails { throw TestFailure.failed("unregister") }
        if self.removalChangesStatus { self.status = .notRegistered }
    })
}

@main @MainActor
struct LoginItemTests {
    static func main() throws {
        let tests: [(String, () throws -> Void)] = [
            ("initialization_and_polling_are_read_only", {
                let f = Fixture()
                f.item.refresh(); f.item.refresh()
                try require(f.calls.isEmpty && !f.item.isRequested, "Opening settings must not register login")
            }),
            ("explicit_enable_disable_and_idempotence", {
                let f = Fixture()
                try require(f.item.setEnabled(true) && f.item.isRequested, "Registration must read back enabled")
                try require(f.item.setEnabled(true) && f.calls == ["register"], "Do not duplicate registration")
                try require(f.item.setEnabled(false) && !f.item.isRequested, "Disable removes the login entry")
                try require(f.item.setEnabled(false) && f.calls == ["register", "unregister"], "Already removed is a no-op")
            }),
            ("external_revocation_is_not_re_registered", {
                let f = Fixture(); f.item.setEnabled(true)
                f.status = .requiresApproval; f.item.refresh(); f.item.refresh()
                try require(f.item.approvalRequired && f.calls == ["register"], "System revocation must remain visible")
                f.status = .notRegistered; f.item.refresh()
                try require(!f.item.isRequested && f.calls == ["register"], "System removal is authoritative")
            }),
            ("pending_approval_can_be_cancelled", {
                let f = Fixture(); f.registeredStatus = .requiresApproval
                try require(f.item.setEnabled(true) && f.item.approvalRequired, "Registered is distinct from approved")
                try require(f.item.setEnabled(false) && !f.item.isRequested && !f.item.approvalRequired,
                    "Unregister pending approval instead of treating it as disabled")
            }),
            ("registration_failure_does_not_show_enabled", {
                let f = Fixture(); f.registrationFails = true
                try require(!f.item.setEnabled(true) && !f.item.isRequested && f.item.message != nil,
                    "Failed registration cannot optimistically enable the control")
                f.registrationFails = false
                try require(f.item.setEnabled(true) && f.item.message == nil, "Explicit retry clears the failure")
            }),
            ("removal_failure_preserves_actual_state", {
                let f = Fixture(); f.item.setEnabled(true); f.removalFails = true
                try require(!f.item.setEnabled(false) && f.item.isRequested && f.item.message != nil,
                    "Failed removal remains requested with an explanation")
            }),
            ("successful_call_requires_system_confirmation", {
                let f = Fixture(); f.registeredStatus = .notRegistered
                try require(!f.item.setEnabled(true) && !f.item.isRequested, "Returning success alone is insufficient")
                f.status = .enabled; f.removalChangesStatus = false
                try require(!f.item.setEnabled(false) && f.item.isRequested, "Full quit must not trust an unconfirmed removal")
            }),
            ("missing_application_is_not_reported_as_removed", {
                let f = Fixture(); f.status = .notFound; f.removalFails = true
                try require(!f.item.setEnabled(false) && f.item.message != nil, "Unknown registration is not confirmed off")
            })
        ]
        var results: [[String: String]] = []
        for (name, run) in tests {
            do { try run(); results.append(["scenario": name, "status": "passed"]) }
            catch { results.append(["scenario": name, "status": "failed", "error": String(describing: error)]) }
        }
        let passed = results.allSatisfy { $0["status"] == "passed" }
        let data = try JSONSerialization.data(withJSONObject: ["passed": passed, "simulated_system_service": true,
            "scenarios": results], options: [.prettyPrinted, .sortedKeys])
        print(String(decoding: data, as: UTF8.self))
        if !passed { exit(1) }
    }
}
