import Foundation
import MLXLLM
import MLXLMCommon
import Testing

@testable import NovaMLXEngine

/// `ensureRegistered` used to flip its "registered" flag before the awaits, so a
/// second concurrent caller returned early and `createModel` failed with
/// `unsupportedModelType` for a type registered a few lines later.
@Suite("Custom model registration")
struct CustomModelRegistrationTests {
    @Test("Concurrent callers all wait for the registration to finish")
    func concurrentCallersSeeEveryType() async throws {
        let types = ["bailing_hybrid", "bailing_moe_v3", "deepseek_v4", "deepseek_v41", "glm5_next", "flint"]
        let minConfig = """
        {"model_type": "TYPE", "hidden_size": 8, "num_hidden_layers": 1}
        """

        await withTaskGroup(of: String?.self) { group in
            // Many contenders: only the first `ensureRegistered` of the process
            // races, so pile every type behind it at once.
            for type in types + types + types + types + types + types + types + types {
                group.addTask {
                    await CustomModelRegistration.ensureRegistered()
                    do {
                        _ = try await LLMTypeRegistry.shared.createModel(
                            configuration: minConfig.replacingOccurrences(of: "TYPE", with: type).data(using: .utf8)!,
                            modelType: type)
                        return nil
                    } catch let error as ModelFactoryError {
                        if case .unsupportedModelType = error { return type }
                        return nil  // a bad tiny config still means the type is registered
                    } catch {
                        return nil
                    }
                }
            }
            var missing: [String] = []
            for await r in group { if let r { missing.append(r) } }
            #expect(missing.isEmpty, "types not registered when a concurrent caller proceeded: \(missing)")
        }
    }
}
