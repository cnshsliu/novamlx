import Foundation
import NovaMLXCore
import Testing

@testable import NovaMLXInference

/// One chat/VLM load or unload at a time: interleaved load/unload for two
/// models on one worker hung every request (2026-12-06).
@Suite("Evicted-model retry")
struct EvictedModelErrorTests {
    @Test("Only the worker's 'Model not found' answer counts as an eviction")
    func detection() {
        #expect(InferenceService.isModelEvictedError(NovaMLXError.inferenceFailed("Model not found: org/model")))
        #expect(InferenceService.isModelEvictedError(NovaMLXError.inferenceFailed("prefill error — model=x: modelNotFound(\"x\")")))
        #expect(!InferenceService.isModelEvictedError(NovaMLXError.inferenceFailed("Out of memory")))
        #expect(InferenceService.isModelEvictedError(NovaMLXError.modelNotFound("org/model")))
    }
}

@Suite("Model use count")
struct ModelUseCountTests {
    @Test("Use count tracks begin/end and waits for idle")
    func countsAndWaits() async {
        let service = ModelUseCounter()
        let id = "org/model-use-test"
        #expect(service.active(id) == 0)
        await service.waitUntilIdle(id, timeout: 5)  // idle: returns at once
        service.begin(id)
        service.begin(id)
        #expect(service.active(id) == 2)
        let waiting = Task { await service.waitUntilIdle(id, timeout: 5) }
        try? await Task.sleep(for: .milliseconds(50))
        #expect(service.active(id) == 2, "still in use while a waiter is parked")
        service.end(id)
        service.end(id)
        await waiting.value
        #expect(service.active(id) == 0)
    }

    @Test("A stuck use cannot block eviction forever")
    func givesUpAfterTimeout() async {
        let service = ModelUseCounter()
        let id = "org/model-stuck-test"
        service.begin(id)
        let started = Date()
        await service.waitUntilIdle(id, timeout: 0.2)
        #expect(Date().timeIntervalSince(started) >= 0.15)
        service.end(id)
    }
}

@Suite("Chat load gate")
struct ChatLoadGateTests {
    @Test("Concurrent holders enter one at a time")
    func serializes() async {
        let gate = ChatLoadGate()
        let active = ActiveCounter()
        await withTaskGroup(of: Int.self) { group in
            for _ in 0..<32 {
                group.addTask {
                    await gate.acquire()
                    let inside = await active.enter()
                    try? await Task.sleep(for: .milliseconds(2))
                    await active.leave()
                    await gate.release()
                    return inside
                }
            }
            for await maxInside in group {
                #expect(maxInside <= 1, "two operations held the gate at once")
            }
        }
    }

    @Test("A waiter is admitted only when the holder releases")
    func releaseHandsOver() async {
        let gate = ChatLoadGate()
        let admitted = Flag()
        await gate.acquire()
        let second = Task {
            await gate.acquire()
            await admitted.set()
            await gate.release()
        }
        try? await Task.sleep(for: .milliseconds(50))
        #expect(await admitted.value == false, "second acquire completed while the gate was held")
        await gate.release()
        await second.value
        #expect(await admitted.value)
    }
}

private actor ActiveCounter {
    private var count = 0
    func enter() -> Int {
        count += 1
        return count
    }
    func leave() { count -= 1 }
}

private actor Flag {
    private var isSet = false
    func set() { isSet = true }
    var value: Bool { isSet }
}
