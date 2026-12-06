import Foundation
import MLXLMCommon
import MLXLLM
import MLXVLM

private func createCustom<C: Codable, M>(
    _ configurationType: C.Type, _ modelInit: @escaping (C) -> M
) -> (Data) throws -> M {
    { data in
        let configuration = try JSONDecoder.json5().decode(C.self, from: data)
        return modelInit(configuration)
    }
}

enum CustomModelRegistration {
    /// The in-flight (or finished) registration. One task for every caller:
    /// a plain "registered" flag set before the awaits let a second caller
    /// return while the first was still between `registerModelType` calls, so
    /// `createModel` failed with `unsupportedModelType` (seen when tests load
    /// models concurrently, and possible for concurrent loads at startup).
    private nonisolated(unsafe) static var registrationTask: Task<Void, Never>?
    private static let lock = NSLock()

    static func ensureRegistered() async {
        let task = lock.withLock { () -> Task<Void, Never> in
            if let task = registrationTask { return task }
            let task = Task { await register() }
            registrationTask = task
            return task
        }
        await task.value
    }

    private static func register() async {
        await LLMTypeRegistry.shared.registerModelType(
            "bailing_hybrid",
            creator: { data in
                // Ling 3.x reuses model_type bailing_hybrid with a KDA + gated-MLA layout.
                if BailingMoeV3Configuration.isV3Config(data) {
                    return BailingMoeV3Model(
                        try JSONDecoder.json5().decode(BailingMoeV3Configuration.self, from: data))
                }
                return BailingHybridModel(
                    try JSONDecoder.json5().decode(BailingHybridConfiguration.self, from: data))
            })
        await LLMTypeRegistry.shared.registerModelType(
            "bailing_moe_v3",
            creator: createCustom(BailingMoeV3Configuration.self, BailingMoeV3Model.init))
        await LLMTypeRegistry.shared.registerModelType(
            "deepseek_v4",
            creator: createCustom(DeepseekV4Configuration.self, DeepseekV4Model.init))
        await LLMTypeRegistry.shared.registerModelType(
            "deepseek_v41",
            creator: { data in
                let flat = try DeepseekV41OfficialLoader.flattenConfig(data)
                let configuration = try JSONDecoder.json5().decode(
                    DeepseekV4Configuration.self, from: flat)
                return DeepseekV4Model(configuration)
            })
        // Glm5NextConfiguration.decode unwraps text_config. JSONDecoder, not json5.
        await LLMTypeRegistry.shared.registerModelType(
            "glm5_next",
            creator: { data in
                let configuration = try Glm5NextConfiguration.decode(from: data)
                return Glm5NextModel(configuration)
            })
        await LLMTypeRegistry.shared.registerModelType(
            "glm5_next_text",
            creator: { data in
                let configuration = try Glm5NextConfiguration.decode(from: data)
                return Glm5NextModel(configuration)
            })
        // Decodable-only: Bolt's time_step_limit uses {"__float__": "Infinity"}.
        await LLMTypeRegistry.shared.registerModelType(
            "nemotron_h_puzzle",
            creator: { data in
                let configuration = try JSONDecoder.json5().decode(
                    NemotronHPuzzleConfiguration.self, from: data)
                return NemotronHPuzzleModel(configuration)
            })
        await LLMTypeRegistry.shared.registerModelType(
            "flint",
            creator: createCustom(FlintConfiguration.self, FlintModel.init))
        await QwenMtpRegistration.ensure()
        await UnlimitedOCRRegistration.register()
    }
}
