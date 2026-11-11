import Observation
import ServiceManagement

@Observable @MainActor
final class LoginItem {
    private(set) var status: SMAppService.Status
    private(set) var message: String?
    @ObservationIgnored private let readStatus: () -> SMAppService.Status
    @ObservationIgnored private let register: () throws -> Void
    @ObservationIgnored private let unregister: () throws -> Void

    init(readStatus: @escaping () -> SMAppService.Status = { SMAppService.mainApp.status },
         register: @escaping () throws -> Void = { try SMAppService.mainApp.register() },
         unregister: @escaping () throws -> Void = { try SMAppService.mainApp.unregister() }) {
        self.readStatus = readStatus
        self.register = register
        self.unregister = unregister
        status = readStatus()
    }

    var isRequested: Bool { status == .enabled || status == .requiresApproval }
    var approvalRequired: Bool { status == .requiresApproval }

    func refresh() { status = readStatus() }

    @discardableResult
    func setEnabled(_ enabled: Bool) -> Bool {
        refresh()
        message = nil
        if enabled ? isRequested : status == .notRegistered { return true }
        do {
            if enabled { try register() }
            else { try unregister() }
            refresh()
            if enabled ? isRequested : status == .notRegistered { return true }
        } catch { refresh() }
        message = enabled ? "登录启动未能设置，请检查系统的登录项设置。" :
            "登录启动未能关闭，请检查系统的登录项设置后重试。"
        return false
    }
}
