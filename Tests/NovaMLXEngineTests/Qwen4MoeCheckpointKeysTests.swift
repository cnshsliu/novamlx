import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Testing

/// Checks the real Qwen4-35B-A3B checkpoint key set against the model without reading
/// weight data: lazy zeros shaped from the safetensors headers. Skips if absent.
@Suite("Qwen4-35B-A3B checkpoint keys")
struct Qwen4MoeCheckpointKeysTests {
    static let dir = URL(fileURLWithPath: ProcessInfo.processInfo.environment["QWEN4_MOE_DIR"]
        ?? "/Volumes/WD/nova-models/Qwen4-35B-A3B-4bit-text")

    static func headerArrays(_ url: URL) throws -> [String: MLXArray] {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        let lenData = handle.readData(ofLength: 8)
        let len = lenData.withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
        let header = try JSONSerialization.jsonObject(
            with: handle.readData(ofLength: Int(len))) as! [String: Any]
        var out = [String: MLXArray]()
        for (key, info) in header where key != "__metadata__" {
            let info = info as! [String: Any]
            let shape = (info["shape"] as! [Int])
            let dtype: DType = switch info["dtype"] as! String {
            case "U32": .uint32
            case "BF16": .bfloat16
            case "F16": .float16
            case "F32": .float32
            default: .bfloat16
            }
            out[key] = MLXArray.zeros(shape, dtype: dtype)
        }
        return out
    }

    @Test("sanitize + quantize + verify(.all) match the checkpoint")
    func keysMatch() throws {
        let config = Self.dir.appendingPathComponent("config.json")
        guard FileManager.default.fileExists(atPath: config.path) else { return }
        let data = try Data(contentsOf: config)
        let model = Qwen4ExpModel(try JSONDecoder().decode(Qwen4ExpConfiguration.self, from: data))
        var weights = [String: MLXArray]()
        let files = try FileManager.default.contentsOfDirectory(at: Self.dir, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "safetensors" }
        for file in files { weights.merge(try Self.headerArrays(file)) { a, _ in a } }
        weights = model.sanitize(weights: weights)
        quantize(model: model) { path, _ in
            weights["\(path).scales"] != nil ? (64, 4, .affine) : nil
        }
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: [.all])
    }
}
