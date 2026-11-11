import Foundation

struct BridgeFailure: Error, LocalizedError, Sendable {
    enum Kind: Sendable { case communication, timeout }
    let message: String
    var kind: Kind = .communication
    var errorDescription: String? { message }
}

@MainActor
final class BridgeClient {
    typealias Completion = @MainActor (Result<Data, BridgeFailure>) -> Void
    typealias Reply = @Sendable (Data?, String?) -> Void
    private var connection: NSXPCConnection?
    private var connectionID: UUID?
    private var pending: [UUID: Completion] = [:]
    private let makeConnection: () -> NSXPCConnection

    init(makeConnection: @escaping () -> NSXPCConnection = {
        NSXPCConnection(machServiceName: "com.gravtice.hearlo.bridge")
    }) {
        self.makeConnection = makeConnection
    }

    func disconnect(reason: String = "后台连接已断开", kind: BridgeFailure.Kind = .communication) {
        let previous = connection
        connection = nil
        connectionID = nil
        previous?.invalidate()
        let callbacks = Array(pending.values)
        pending.removeAll()
        // A completion may immediately retry; clear the old generation first.
        for callback in callbacks { callback(.failure(BridgeFailure(message: reason, kind: kind))) }
    }

    private func resolve(_ id: UUID, data: Data?, error: String?) {
        guard let completion = pending.removeValue(forKey: id) else { return }
        if let error { completion(.failure(BridgeFailure(message: error))) }
        else { completion(.success(data ?? Data())) }
    }

    private func perform(_ operation: (any HearloBridgeProtocol, @escaping Reply) -> Void,
                         completion: @escaping Completion) {
        guard pending.count < 4 else {
            completion(.failure(BridgeFailure(message: "后台正在处理上一项操作，请稍后重试")))
            return
        }
        if connection == nil {
            guard let requirement = HearloPeerRequirement("com.gravtice.hearlo.bridge") else {
                completion(.failure(BridgeFailure(message: "当前应用缺少有效开发或发布签名")))
                return
            }
            let newConnection = makeConnection()
            let connectionID = UUID()
            newConnection.remoteObjectInterface = HearloBridgeInterface()
            newConnection.setCodeSigningRequirement(requirement)
            newConnection.interruptionHandler = { @Sendable [weak self] in
                Task { @MainActor in
                    if self?.connectionID == connectionID { self?.disconnect() }
                }
            }
            newConnection.invalidationHandler = { @Sendable [weak self] in
                Task { @MainActor in
                    if self?.connectionID == connectionID { self?.disconnect() }
                }
            }
            connection = newConnection
            self.connectionID = connectionID
            newConnection.resume()
        }
        let id = UUID()
        pending[id] = completion
        let finish: Reply = { [weak self] data, error in
            Task { @MainActor in self?.resolve(id, data: data, error: error) }
        }
        guard let proxy = connection?.remoteObjectProxyWithErrorHandler({ @Sendable error in
            finish(nil, error.localizedDescription)
        }) as? any HearloBridgeProtocol else {
            resolve(id, data: nil, error: "无法连接声音后台")
            return
        }
        operation(proxy, finish)
        Task { [weak self] in
            try? await Task.sleep(for: .seconds(3))
            guard let self, self.pending[id] != nil else { return }
            self.disconnect(reason: "声音后台暂时没有响应", kind: .timeout)
        }
    }

    func state(completion: @escaping Completion) {
        perform({ proxy, reply in proxy.readState { reply($0, nil) } }, completion: completion)
    }

    func outputs(completion: @escaping Completion) {
        perform({ proxy, reply in proxy.readOutputs { reply($0, $1) } }, completion: completion)
    }

    func start(application: String, output: String, enabled: Bool, strength: String = "strong", model: String = "light", completion: @escaping Completion) {
        perform({ proxy, reply in
            proxy.startApplication(application, outputUID: output, processingEnabled: enabled, strength: strength, model: model) { reply(nil, $0) }
        }, completion: completion)
    }

    func setProcessing(_ enabled: Bool, completion: @escaping Completion) {
        perform({ proxy, reply in proxy.setProcessingEnabled(enabled) { reply(nil, $0) } }, completion: completion)
    }

    func setStrength(_ strength: String, completion: @escaping Completion) {
        perform({ proxy, reply in proxy.setProcessingStrength(strength) { reply(nil, $0) } }, completion: completion)
    }

    func setModel(_ model: String, completion: @escaping Completion) {
        perform({ proxy, reply in proxy.setProcessingModel(model) { reply(nil, $0) } }, completion: completion)
    }

    func stop(completion: @escaping Completion) {
        perform({ proxy, reply in proxy.stop { reply(nil, $0) } }, completion: completion)
    }

    func markEffectSample(completion: @escaping Completion) {
        perform({ proxy, reply in proxy.markEffectSample { reply(nil, $0) } }, completion: completion)
    }

    func setEffectSampling(_ enabled: Bool, completion: @escaping Completion) {
        perform({ proxy, reply in proxy.setEffectSamplingEnabled(enabled) { reply(nil, $0) } }, completion: completion)
    }

    func switchOutput(_ output: String, completion: @escaping Completion) {
        perform({ proxy, reply in proxy.switchOutputUID(output) { reply(nil, $0) } }, completion: completion)
    }
}
