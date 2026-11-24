import Foundation
import HTTPTypes
import Hummingbird
import NIOCore
import NovaMLXCore
import NovaMLXUtils

/// Serves Inkling 2 Mini through mlx-vlm with the checkpoint's bundled DSpark head.
/// The Swift engine has no ``inkling2_loop`` loader. Chat for this model id is
/// forwarded to ``Scripts/inkling2_serve.py``.
enum Inkling2Bridge {
    static let modelID = "thinkingmachines/Inkling-2-Mini"
    static let port = 6595

    static var modelDirectory: URL {
        if let override = ProcessInfo.processInfo.environment["NOVAMLX_INKLING2_MODEL"],
           !override.isEmpty {
            return URL(fileURLWithPath: override)
        }
        return URL(fileURLWithPath: "/Volumes/WD/inkling/Inkling-2-Mini")
    }

    static var pythonURL: URL {
        if let override = ProcessInfo.processInfo.environment["NOVAMLX_INKLING2_PYTHON"],
           !override.isEmpty {
            return URL(fileURLWithPath: override)
        }
        return URL(fileURLWithPath: "/Volumes/WD/venvs/inkling2/bin/python")
    }

    static var scriptURL: URL {
        if let override = ProcessInfo.processInfo.environment["NOVAMLX_INKLING2_SCRIPT"],
           !override.isEmpty {
            return URL(fileURLWithPath: override)
        }
        return URL(fileURLWithPath: "/Users/lucas/dev/novamlx/Scripts/inkling2_serve.py")
    }

    static func handles(_ model: String) -> Bool {
        model == modelID || model.hasSuffix("/Inkling-2-Mini")
    }

    /// Official weights plus the bundled drafter file are on disk.
    static var weightsReady: Bool {
        let root = modelDirectory
        let model = root.appendingPathComponent("model-00001-of-00001.safetensors")
        let draft = root.appendingPathComponent("mtp.safetensors")
        let modelSize = (try? model.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
        let draftSize = (try? draft.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
        // The official shard is 19_526_019_168 bytes. aria2 passes 1 GB long
        // before the file is readable, and a sibling `.aria2` means it is still partial.
        let partial = FileManager.default.fileExists(atPath: model.path + ".aria2")
            || FileManager.default.fileExists(atPath: draft.path + ".aria2")
        return !partial && modelSize >= 19_400_000_000 && draftSize >= 600_000_000
    }

    static func forward(body: Data) async throws -> Response {
        guard weightsReady else {
            throw NovaMLXError.inferenceFailed(
                "Inkling 2 Mini weights are not on disk yet at \(modelDirectory.path). "
                + "The download includes model-00001-of-00001.safetensors and mtp.safetensors."
            )
        }
        guard FileManager.default.fileExists(atPath: pythonURL.path),
              FileManager.default.fileExists(atPath: scriptURL.path) else {
            throw NovaMLXError.inferenceFailed(
                "Inkling 2 runner is missing. Expected \(pythonURL.path) and \(scriptURL.path)."
            )
        }
        try await Engine.shared.ensureStarted()
        return try await Engine.shared.postChat(body)
    }
}

private final class Engine: @unchecked Sendable {
    static let shared = Engine()

    private let lock = NSLock()
    private var process: Process?
    private var stderr: Pipe?

    private init() {}

    func ensureStarted() async throws {
        if await healthOK() { return }
        startProcess()
        let deadline = Date().addingTimeInterval(30)
        while Date() < deadline {
            if await healthOK() { return }
            if process?.isRunning == false {
                throw NovaMLXError.inferenceFailed(
                    "Inkling 2 process exited before it opened port \(Inkling2Bridge.port)."
                )
            }
            try await Task.sleep(for: .milliseconds(400))
        }
        throw NovaMLXError.inferenceFailed(
            "Inkling 2 did not open http://127.0.0.1:\(Inkling2Bridge.port)/health."
        )
    }

    func postChat(_ body: Data) async throws -> Response {
        var request = URLRequest(url: URL(string: "http://127.0.0.1:\(Inkling2Bridge.port)/v1/chat/completions")!)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = body
        request.timeoutInterval = 900
        let (data, urlResponse) = try await URLSession.shared.data(for: request)
        guard let http = urlResponse as? HTTPURLResponse else {
            throw NovaMLXError.inferenceFailed("Inkling 2 returned a non-HTTP response.")
        }
        let type = http.value(forHTTPHeaderField: "Content-Type") ?? "application/json"
        var headers = HTTPFields()
        headers[.contentType] = type.hasPrefix("text/event-stream")
            ? "text/event-stream"
            : "application/json"
        return Response(
            status: .init(integerLiteral: http.statusCode),
            headers: headers,
            body: .init(byteBuffer: ByteBuffer(data: data))
        )
    }

    private func healthOK() async -> Bool {
        guard let url = URL(string: "http://127.0.0.1:\(Inkling2Bridge.port)/health") else { return false }
        var request = URLRequest(url: url)
        request.timeoutInterval = 2
        guard let (_, response) = try? await URLSession.shared.data(for: request),
              let http = response as? HTTPURLResponse else { return false }
        return http.statusCode == 200
    }

    private func startProcess() {
        lock.lock()
        defer { lock.unlock() }
        if process?.isRunning == true { return }
        // Drop the previous child's pipe before replacing it, so its reader
        // cannot keep firing after that process is gone.
        if let old = stderr {
            old.fileHandleForReading.readabilityHandler = nil
            try? old.fileHandleForReading.close()
            stderr = nil
        }
        let pipe = Pipe()
        let proc = Process()
        proc.executableURL = Inkling2Bridge.pythonURL
        proc.arguments = [
            Inkling2Bridge.scriptURL.path,
            "--model", Inkling2Bridge.modelDirectory.path,
            "--port", String(Inkling2Bridge.port),
        ]
        proc.standardOutput = pipe
        proc.standardError = pipe
        do {
            try proc.run()
        } catch {
            NovaMLXLog.error("[Inkling2] failed to start: \(error.localizedDescription)")
            return
        }
        process = proc
        stderr = pipe
        // The child holds its own copy of the write end. Closing ours lets
        // the reader see EOF when the child exits.
        try? pipe.fileHandleForWriting.close()
        NovaMLXLog.info("[Inkling2] started pid \(proc.processIdentifier) draft=bundled")
        pipe.fileHandleForReading.readabilityHandler = { handle in
            let data = handle.availableData
            // Empty data means EOF. The handler keeps firing at EOF until it
            // is removed, which spun one host core at ~100% after a child died.
            if data.isEmpty {
                handle.readabilityHandler = nil
                return
            }
            guard let line = String(data: data, encoding: .utf8) else { return }
            for row in line.split(whereSeparator: \.isNewline) where !row.isEmpty {
                NovaMLXLog.info("[Inkling2] \(row)")
            }
        }
    }
}
