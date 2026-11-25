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
    private nonisolated(unsafe) static var registered = false

    static func ensureRegistered() async {
        guard !registered else { return }
        registered = true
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
