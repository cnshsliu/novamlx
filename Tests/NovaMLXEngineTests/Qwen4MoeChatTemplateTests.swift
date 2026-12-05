import Foundation
import Testing
import Tokenizers
import NovaMLXCore
@testable import NovaMLXUtils

/// The bundled Qwen4-35B-A3B template must parse in swift-jinja (upstream's
/// `for x in a + [none]` does not) and honor enable_thinking. Uses the real
/// tokenizer when the checkpoint is present; skips otherwise.
@Suite("Qwen4-35B-A3B chat template")
struct Qwen4MoeChatTemplateTests {
    static let dir = URL(fileURLWithPath: "/Volumes/WD/nova-models/Qwen4-35B-A3B-4bit-text")

    static var bundledTemplate: String? {
        let src = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Sources/NovaMLXEngine/ChatTemplates/qwen4_moe.jinja")
        return try? String(contentsOf: src, encoding: .utf8)
    }

    @Test("renders with thinking on and off, and with tool turns")
    func renders() async throws {
        guard FileManager.default.fileExists(atPath: Self.dir.appendingPathComponent("tokenizer.json").path),
              let template = Self.bundledTemplate else { return }
        let tokenizer = try await AutoTokenizer.from(modelFolder: Self.dir)
        let messages: [[String: any Sendable]] = [
            ["role": "user", "content": "hi"],
            ["role": "assistant", "content": "", "tool_calls": [
                ["id": "c1", "type": "function",
                 "function": ["name": "pwd", "arguments": [String: String]()] as [String: any Sendable],
                ] as [String: any Sendable],
            ]],
            ["role": "tool", "tool_call_id": "c1", "content": "/work"],
        ]
        for think in [false, true] {
            let ids = try tokenizer.applyChatTemplate(
                messages: messages, chatTemplate: .literal(template), addGenerationPrompt: true,
                truncation: false, maxLength: nil, tools: nil,
                additionalContext: ["enable_thinking": think])
            let text = tokenizer.decode(tokens: ids, skipSpecialTokens: false)
            #expect(text.hasPrefix("<|im_start|>system\nReasoning effort is set to \(think ? "high" : "off")."))
            #expect(text.contains("<|im_start|>tool\n/work\n<|im_end|>"))
            #expect(text.hasSuffix(think ? "<|im_start|>assistant\n<think>" : "<think></think>"))
        }
    }
}

@Suite("Bundled template registry")
struct BundledTemplateRegistryTests {
    @Test("template-registry.json is found in the built resource bundle")
    func found() throws {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let bundleURL = root.appendingPathComponent(".build/out/Products/Debug/NovaMLX_NovaMLXUtils.bundle")
        guard let bundle = Bundle(url: bundleURL) else { return }
        let url = try #require(ChatTemplateRegistry.registryURL(in: bundle))
        let text = try String(contentsOf: url, encoding: .utf8)
        #expect(text.contains("\"qwen_Qwen4MoeForConditionalGeneration\": \"qwen4_moe\""))
    }
}
