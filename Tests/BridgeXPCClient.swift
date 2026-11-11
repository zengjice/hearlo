import Darwin
import Foundation

struct CheckFailure: Error { let message: String }

@MainActor
final class RawCall {
    var continuation: CheckedContinuation<Result<Data, BridgeFailure>, Never>?
    func finish(_ result: Result<Data, BridgeFailure>) {
        let pending = continuation
        continuation = nil
        pending?.resume(returning: result)
    }
}

@MainActor @main
struct BridgeXPCClient {
    static func require(_ value: Bool, _ message: String) throws {
        if !value { throw CheckFailure(message: message) }
    }
    static func call(_ action: (@escaping BridgeClient.Completion) -> Void) async -> Result<Data, BridgeFailure> {
        await withCheckedContinuation { continuation in action { continuation.resume(returning: $0) } }
    }
    static func read(_ client: BridgeClient) async throws -> [String: Any] {
        let data = try await call(client.state).get()
        return try JSONSerialization.jsonObject(with: data) as! [String: Any]
    }
    static func until(_ client: BridgeClient, _ predicate: ([String: Any]) -> Bool) async throws -> [String: Any] {
        let deadline = ProcessInfo.processInfo.systemUptime + 4
        while ProcessInfo.processInfo.systemUptime < deadline {
            if let value = try? await read(client), predicate(value) { return value }
            try await Task.sleep(for: .milliseconds(40))
        }
        throw CheckFailure(message: "Expected XPC state was not observed")
    }
    static func detector(_ state: [String: Any]) -> [String: Any] {
        let probe = state["probe"] as? [String: Any]
        let analysis = probe?["analysis"] as? [String: Any]
        return analysis?["detector"] as? [String: Any] ?? [:]
    }
    static func rawState(_ endpoint: NSXPCListenerEndpoint) async -> Result<Data, BridgeFailure> {
        let connection = NSXPCConnection(listenerEndpoint: endpoint)
        connection.remoteObjectInterface = HearloBridgeInterface()
        connection.resume()
        let request = RawCall()
        let result = await withCheckedContinuation { continuation in
            request.continuation = continuation
            let proxy = connection.remoteObjectProxyWithErrorHandler { @Sendable error in
                Task { @MainActor in request.finish(.failure(BridgeFailure(message: error.localizedDescription))) }
            } as! any HearloBridgeProtocol
            proxy.readState { data in Task { @MainActor in request.finish(.success(data)) } }
            Task {
                try? await Task.sleep(for: .seconds(2))
                request.finish(.failure(BridgeFailure(message: "Raw connection timed out")))
            }
        }
        connection.invalidate()
        return result
    }

    static func main() async {
        signal(SIGPIPE, SIG_IGN)
        let scenario = CommandLine.arguments.last!
        var report: [String: Any] = ["status": "failed", "scenario": scenario, "synthetic_audio": true, "client_pid": getpid()]
        var endpoint: NSXPCListenerEndpoint?
        var connectionsCreated = 0
        let client = BridgeClient(makeConnection: {
            connectionsCreated += 1
            return NSXPCConnection(listenerEndpoint: endpoint!)
        })
        var suspended: pid_t?
        defer { if let suspended { kill(suspended, SIGCONT) }; client.disconnect() }
        do {
            let fixture = try JSONSerialization.jsonObject(with: Data(contentsOf:
                Bundle.main.resourceURL!.appendingPathComponent("fixture.json"))) as! [String: String]
            let directory = URL(fileURLWithPath: fixture["directory"]!)
            endpoint = HearloTestEndpoint()
            try require(endpoint != nil, "Could not obtain the isolated listener endpoint")
            func serverPID() throws -> pid_t {
                let line = try String(contentsOf: directory.appendingPathComponent("services.jsonl"), encoding: .utf8)
                    .split(separator: "\n").last!
                let value = try JSONSerialization.jsonObject(with: Data(line.utf8)) as! [String: Int]
                return pid_t(value["pid"]!)
            }
            if scenario == "bad_server" {
                _ = try await rawState(endpoint!).get()
                report["raw_connection_works"] = true
                try await Task.sleep(for: .milliseconds(200))
            }
            if ["bad_client", "bad_server", "adhoc_client"].contains(scenario) {
                if scenario == "adhoc_client" {
                    let raw = await rawState(endpoint!)
                    if case .success = raw { throw CheckFailure(message: "Unsigned team identity reached the service") }
                    report["raw_connection_rejected"] = true
                }
                let rejected = await call(client.state)
                if case .success = rejected { throw CheckFailure(message: "Invalid peer signature was accepted") }
                if case .failure(let error) = rejected { report["rejection"] = error.message }
            } else {
                report["initial"] = try await read(client)
                let originalServer = try serverPID()
                report["initial_server_pid"] = originalServer
                if scenario == "normal" {
                    let outputs = try await call(client.outputs).get()
                    try require((try JSONSerialization.jsonObject(with: outputs) as! [Any]).count == 1, "Device query failed over XPC")
                    _ = try await call { client.start(application: fixture["source"]!, output: "fixture-output", enabled: false, completion: $0) }.get()
                    let original = try await until(client) { $0["phase"] as? String == "running" }
                    report["original"] = original
                    _ = try await call { client.setProcessing(true, completion: $0) }.get()
                    report["enabled"] = try await until(client) { detector($0)["state"] as? String == "ready" }
                    let competing = BridgeClient(makeConnection: { NSXPCConnection(listenerEndpoint: endpoint!) })
                    let attempt = await call(competing.state)
                    if case .success = attempt { throw CheckFailure(message: "Second controller took over an owned service") }
                    competing.disconnect()
                    try require(try await read(client)["worker_pid"] as? Int == original["worker_pid"] as? Int,
                                "Rejected competitor affected the active worker")
                    _ = try await call { client.switchOutput("fixture-output-2", completion: $0) }.get()
                    let switched = try await until(client) {
                        $0["output_uid"] as? String == "fixture-output-2" && $0["switching"] as? Bool == false
                    }
                    report["switched"] = switched
                    client.disconnect()
                    let resumed = try await until(client) {
                        $0["processing_requested"] as? Bool == false && detector($0)["state"] as? String == "disabled"
                    }
                    try require(resumed["worker_pid"] as? Int == switched["worker_pid"] as? Int,
                                "Connection loss replaced the worker instead of pausing processing")
                    report["reattached_original"] = resumed
                    _ = try await call(client.stop).get()
                    report["stopped"] = try await read(client)
                } else if scenario == "backend_crash" {
                    _ = try await call { client.start(application: fixture["source"]!, output: "fixture-output", enabled: false, completion: $0) }.get()
                    report["before_crash"] = try await until(client) { $0["phase"] as? String == "running" }
                    try require(kill(originalServer, SIGKILL) == 0, "Cannot kill owned service")
                    try await Task.sleep(for: .milliseconds(100))
                    let reconnectStart = ProcessInfo.processInfo.systemUptime
                    endpoint = HearloTestEndpoint()
                    report["test_rendezvous_seconds"] = ProcessInfo.processInfo.systemUptime - reconnectStart
                    try require(endpoint != nil, "Could not reconnect to the restarted test service")
                    report["reconnected"] = try await until(client) { $0["phase"] as? String == "stopped" }
                    report["new_server_pid"] = try serverPID()
                    try require(try serverPID() != originalServer, "Service did not restart")
                } else {
                    try require(kill(originalServer, SIGSTOP) == 0, "Cannot suspend owned service")
                    suspended = originalServer
                    let resumer = Task {
                        try? await Task.sleep(for: .milliseconds(scenario == "explicit_cancel" ? 250 : 3250))
                        kill(originalServer, SIGCONT)
                    }
                    if scenario == "timeout_reentrant" {
                        var callbacks = 0
                        var firstError = ""
                        var wasTimeout = false
                        var recreatedConnection = false
                        let followup: Result<Data, BridgeFailure> = await withCheckedContinuation { continuation in
                            client.state { result in
                                callbacks += 1
                                if case .success = result {
                                    continuation.resume(returning: .failure(BridgeFailure(message: "Suspended service replied")))
                                    return
                                }
                                if case .failure(let error) = result {
                                    firstError = error.message
                                    wasTimeout = error.kind == .timeout
                                }
                                let previousCount = connectionsCreated
                                client.state { value in callbacks += 1; continuation.resume(returning: value) }
                                recreatedConnection = connectionsCreated == previousCount + 1
                            }
                        }
                        await resumer.value
                        try await Task.sleep(for: .milliseconds(200))
                        report["callbacks"] = callbacks
                        report["first_error"] = firstError
                        report["reentrant_connection_recreated"] = recreatedConnection
                        // The paused server may still own the invalidated connection.
                        // A new connection must be made here; readiness is checked below.
                        if case .failure(let error) = followup { report["followup_error"] = error.message }
                        else { report["followup_succeeded"] = true }
                        try require(recreatedConnection, "Reentrant request reused the expired connection")
                        try require(firstError == "声音后台暂时没有响应", "First request did not reach its deadline")
                        try require(wasTimeout, "A real RPC timeout must have a typed cause")
                        try require(callbacks == 2, "Timeout/follow-up callback count mismatch")
                    } else {
                        let count = scenario == "explicit_cancel" ? 1 : 5
                        var callbacks = Array(repeating: 0, count: count)
                        var errors = Array(repeating: "", count: count)
                        for index in 0..<count {
                            client.state { result in
                                callbacks[index] += 1
                                if case .failure(let error) = result { errors[index] = error.message }
                            }
                        }
                        if scenario == "explicit_cancel" { client.disconnect() }
                        else { try require(callbacks[4] == 1 && callbacks[0..<4].allSatisfy { $0 == 0 }, "Pending request limit was not enforced") }
                        await resumer.value
                        try await Task.sleep(for: .milliseconds(200))
                        try require(callbacks.allSatisfy { $0 == 1 } && errors.allSatisfy { !$0.isEmpty }, "Requests did not fail exactly once")
                        report["callback_counts"] = callbacks
                        report["errors"] = errors
                    }
                    suspended = nil
                    report["after_late_replies"] = try await until(client) { $0["phase"] as? String == "stopped" }
                }
            }
            report["connections_created"] = connectionsCreated
            report["status"] = "passed"
        } catch {
            report["error"] = String(describing: error)
        }
        if let suspended { kill(suspended, SIGCONT) }
        client.disconnect()
        let data = try! JSONSerialization.data(withJSONObject: report, options: [.sortedKeys])
        FileHandle.standardOutput.write(data)
        FileHandle.standardOutput.write(Data([10]))
        exit(report["status"] as? String == "passed" ? 0 : 1)
    }
}
