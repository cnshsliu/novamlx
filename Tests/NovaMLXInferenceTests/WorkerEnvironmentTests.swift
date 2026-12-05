import Testing

@testable import NovaMLXInference

@Suite("Worker environment")
struct WorkerEnvironmentTests {
    @Test("host per-op command buffer limits do not reach the worker")
    func dropsHostBufferLimits() {
        let env = WorkerSupervisor.workerEnvironment(from: [
            "MLX_MAX_OPS_PER_BUFFER": "1", "MLX_MAX_MB_PER_BUFFER": "1", "HOME": "/h",
        ])
        #expect(env["MLX_MAX_OPS_PER_BUFFER"] == nil)
        #expect(env["MLX_MAX_MB_PER_BUFFER"] == nil)
        #expect(env["HOME"] == "/h")
    }

    @Test("NOVAMLX_WORKER_ overrides set the worker's limits")
    func workerOverride() {
        let env = WorkerSupervisor.workerEnvironment(from: [
            "MLX_MAX_OPS_PER_BUFFER": "1", "NOVAMLX_WORKER_MLX_MAX_OPS_PER_BUFFER": "8",
        ])
        #expect(env["MLX_MAX_OPS_PER_BUFFER"] == "8")
        #expect(env["MLX_MAX_MB_PER_BUFFER"] == nil)
    }
}
