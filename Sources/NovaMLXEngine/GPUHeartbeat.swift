import Foundation
import MLX
import MLXLMCommon

/// Keeps the GPU warm on the resident model between requests.
///
/// After about a second idle the next request's work runs several times slower
/// until the GPU ramps back up: a 57-token Qwen4 prefill took 80 ms back to
/// back and 280 ms after 1–3 s idle (0.2 s extra TTFT per request). Tiny
/// kernels do not prevent it; touching the model's weights does. For
/// `windowSeconds` after the last request, and only while none is running,
/// this runs a one-token forward of the most recent model on a scratch cache
/// every `periodMs` on the MLX thread. Measured: 57-token prefill after 2 s
/// idle 280 → 100 ms. `NOVAMLX_GPU_HEARTBEAT_S=0` disables it.
final class GPUHeartbeat: @unchecked Sendable {
    static let shared = GPUHeartbeat()

    private let lock = NSLock()
    private var active = 0
    private var lastRequest = Date.distantPast
    private var started = false
    private var model: (any LanguageModel)?

    let windowSeconds: Double =
        Double(ProcessInfo.processInfo.environment["NOVAMLX_GPU_HEARTBEAT_S"] ?? "") ?? 20
    let periodMs: Double =
        Double(ProcessInfo.processInfo.environment["NOVAMLX_GPU_HEARTBEAT_MS"] ?? "") ?? 400

    /// A request started using the GPU.
    func begin() {
        lock.lock()
        active += 1
        lastRequest = Date()
        let needStart = !started && windowSeconds > 0
        started = started || needStart
        lock.unlock()
        if needStart { start() }
    }

    /// A request finished.
    func end() {
        lock.lock()
        active = max(0, active - 1)
        lastRequest = Date()
        lock.unlock()
    }

    /// The model the next heartbeats exercise (the last one that decoded).
    func setModel(_ value: any LanguageModel) {
        lock.lock()
        model = value
        lock.unlock()
    }

    /// Drop the model reference (on unload), so it can be freed.
    func clearModel() {
        lock.lock()
        model = nil
        lock.unlock()
    }

    private func beatTarget() -> (any LanguageModel)? {
        lock.lock()
        defer { lock.unlock() }
        guard active == 0, Date().timeIntervalSince(lastRequest) < windowSeconds else { return nil }
        return model
    }

    private func start() {
        let thread = Thread { [self] in
            let period = max(periodMs, 10) / 1000
            while true {
                Thread.sleep(forTimeInterval: period)
                guard let model = beatTarget() else { continue }
                MLXGPUExecutor.shared.sync {
                    // Re-check on the MLX thread: a request may have started.
                    guard self.beatTarget() != nil,
                          let cache = try? model.newCache(parameters: nil)
                    else { return }
                    let logits = model(MLXArray([Int32(0)]).reshaped(1, 1), cache: cache)
                    eval(logits)
                }
            }
        }
        thread.name = "novamlx.gpu.heartbeat"
        thread.qualityOfService = .utility
        thread.start()
    }
}
