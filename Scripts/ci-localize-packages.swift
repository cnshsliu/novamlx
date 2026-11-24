#!/usr/bin/env swift
// CI only: point the freshly cloned vendor packages at one local mlx-swift /
// mlx-swift-lm checkout and give them the package names Package.swift imports.
// Run from the repo root after vendors/ and mlx-swift-lm/ are cloned.

import Foundation

/// Scan `text` for `key(` … matching `)` blocks and let `transform` replace them.
func rewriteBlocks(_ text: String, keys: [String], _ transform: (String) -> String?) -> String {
    let chars = Array(text)
    var out = ""
    var i = 0
    func find(_ key: String, from start: Int) -> Int? {
        let k = Array(key)
        var j = start
        while j + k.count <= chars.count {
            if chars[j] == k[0] && chars[j..<(j + k.count)].elementsEqual(k) { return j }
            j += 1
        }
        return nil
    }
    while i < chars.count {
        let hits = keys.compactMap { key in find(key, from: i).map { ($0, key) } }
        guard let (j, key) = hits.min(by: { $0.0 < $1.0 }) else {
            out += String(chars[i...])
            break
        }
        var k = j + key.count
        var depth = 1
        while k < chars.count && depth > 0 {
            if chars[k] == "(" { depth += 1 } else if chars[k] == ")" { depth -= 1 }
            k += 1
        }
        let block = String(chars[j..<k])
        out += String(chars[i..<j])
        if let replacement = transform(block) {
            out += replacement
            if replacement.isEmpty {
                // Removing a block: drop trailing whitespace and one comma.
                while k < chars.count && " \t\r\n".contains(chars[k]) { k += 1 }
                if k < chars.count && chars[k] == "," { k += 1 }
            }
        } else {
            out += block
        }
        i = k
    }
    return out
}

func replacePackage(_ text: String, _ urlExact: String, _ replacement: String) -> String {
    rewriteBlocks(text, keys: [".package("]) { $0.contains(urlExact) ? replacement : nil }
}

// `.executable(` is the product form and is not a prefix of
// `.executableTarget(`, so both are listed.
func removeBlocks(_ text: String, _ needle: String) -> String {
    let keys = [".package(", ".target(", ".library(", ".executable(", ".executableTarget(", ".testTarget("]
    return rewriteBlocks(text, keys: keys) { $0.contains(needle) ? "" : nil }
}

func read(_ path: String) -> String {
    guard let s = try? String(contentsOfFile: path, encoding: .utf8) else {
        FileHandle.standardError.write(Data("cannot read \(path)\n".utf8))
        exit(1)
    }
    return s
}

func write(_ path: String, _ text: String) {
    do { try text.write(toFile: path, atomically: false, encoding: .utf8) } catch {
        FileHandle.standardError.write(Data("cannot write \(path): \(error)\n".utf8))
        exit(1)
    }
}

func replacingFirst(_ s: String, _ old: String, _ new: String) -> String {
    guard let r = s.range(of: old) else { return s }
    return s.replacingCharacters(in: r, with: new)
}

let transformers = #".package(url: "https://github.com/huggingface/swift-transformers", from: "1.3.3")"#

func patch(_ path: String, mlx: String, lm: String? = nil, packageName: String? = nil) {
    let original = read(path)
    var text = original
    for url in [#"https://github.com/ml-explore/mlx-swift""#, #"https://github.com/ml-explore/mlx-swift.git""#] {
        text = replacePackage(text, url, ".package(path: \"\(mlx)\")")
    }
    if let lm {
        for url in [#"https://github.com/ml-explore/mlx-swift-lm""#, #"https://github.com/ml-explore/mlx-swift-lm.git""#] {
            text = replacePackage(text, url, ".package(path: \"\(lm)\", traits: [])")
        }
    }
    for url in [#"https://github.com/huggingface/swift-transformers""#, #"https://github.com/huggingface/swift-transformers.git""#] {
        text = replacePackage(text, url, transformers)
    }
    if let packageName {
        text = replacingFirst(text, #"name: "Flux2Swift""#, "name: \"\(packageName)\"")
        text = replacingFirst(text, #"name: "LTX2""#, "name: \"\(packageName)\"")
    }
    if text != original {
        write(path, text)
        print("patched \(path)")
    }
}

func retarget(_ path: String, _ url: String, _ dest: String) {
    var text = read(path)
    text = replacePackage(text, url, ".package(path: \"\(dest)\")")
    text = replacePackage(text, String(url.dropLast()) + ".git\"", ".package(path: \"\(dest)\")")
    write(path, text)
}

patch("mlx-swift-lm/Package.swift", mlx: "../vendors/mlx-swift")
for name in ["mlx-swift-dots-tts", "flux.swift", "zimage.swift", "qwen.image.swift",
             "flux-2-swift-mlx", "ltx2-swift", "moss-image-swift"] {
    let packageName = (name == "flux-2-swift-mlx" || name == "ltx2-swift") ? name : nil
    patch("vendors/\(name)/Package.swift", mlx: "../mlx-swift", lm: "../../mlx-swift-lm", packageName: packageName)
}
for name in ["swift-mlx-profiler", "mlx-exact-conv-swift", "mlx-profiling",
             "mlx-block-stream-swift", "mlx-engine-swift", "flux2-vae-mlx-swift"] {
    patch("vendors/\(name)/Package.swift", mlx: "../mlx-swift")
}
let block = "vendors/mlx-block-stream-swift/Package.swift"
write(block, replacingFirst(read(block), #"name: "BlockStreamKit""#, #"name: "mlx-block-stream-swift""#))

let flux = "vendors/flux-2-swift-mlx/Package.swift"
retarget(flux, #"https://github.com/VincentGourbin/swift-mlx-profiler""#, "../swift-mlx-profiler")
var fluxText = read(flux)
// FluxGemma4VLM is unused and pulls a second mlx-swift-lm. Flux2CLI depends on
// it; its product is a separate .executable( entry and must go too.
fluxText = removeBlocks(fluxText, "gemma-4-swift-mlx")
fluxText = removeBlocks(fluxText, "FluxGemma4VLM")
fluxText = removeBlocks(fluxText, "Flux2CLI")
write(flux, fluxText)

let ltx = "vendors/ltx2-swift/Package.swift"
for (url, dest) in [
    (#"https://github.com/xocialize/mlx-exact-conv-swift""#, "../mlx-exact-conv-swift"),
    (#"https://github.com/xocialize/mlx-profiling""#, "../mlx-profiling"),
    (#"https://github.com/xocialize/mlx-block-stream-swift""#, "../mlx-block-stream-swift"),
    (#"https://github.com/xocialize/mlx-engine-swift""#, "../mlx-engine-swift"),
] {
    retarget(ltx, url, dest)
}
let moss = "vendors/moss-image-swift/Package.swift"
retarget(moss, #"https://github.com/xocialize/flux2-vae-mlx-swift""#, "../flux2-vae-mlx-swift")
retarget(moss, #"https://github.com/xocialize/mlx-engine-swift""#, "../mlx-engine-swift")
retarget("vendors/flux2-vae-mlx-swift/Package.swift",
         #"https://github.com/xocialize/mlx-exact-conv-swift""#, "../mlx-exact-conv-swift")
print("retargeted flux-2, ltx2, and moss-image transitive packages")

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data("error: \(message)\n".utf8))
    exit(1)
}

/// Replace every occurrence of `old`, requiring exactly `count` of them.
func replaceCount(_ path: String, _ old: String, _ new: String, _ count: Int) {
    let text = read(path)
    let found = text.components(separatedBy: old).count - 1
    if found != count { fail("\(path) expected \(count) occurrences, found \(found)") }
    write(path, text.replacingOccurrences(of: old, with: new))
}

// mlx-swift main keeps Cmlx as an internal target. NovaMLXDistributed
// imports it, which SwiftPM only allows through a product.
let mlxManifest = "vendors/mlx-swift/Package.swift"
var mlxText = read(mlxManifest)
let mlxLibrary = #".library(name: "MLX", targets: ["MLX"]),"#
if !mlxText.contains(#".library(name: "Cmlx""#) {
    if !mlxText.contains(mlxLibrary) { fail("mlx-swift products did not contain the MLX library") }
    mlxText = replacingFirst(mlxText, mlxLibrary, #".library(name: "Cmlx", targets: ["Cmlx"]),"# + "\n        " + mlxLibrary)
}
// A clean clone has no cmake output. Excluding it warns
// "Invalid Exclude .../mlx/build: File not found."
if !FileManager.default.fileExists(atPath: "vendors/mlx-swift/Source/Cmlx/mlx/build") {
    mlxText = replacingFirst(mlxText, "        \"mlx/build\",\n", "")
}
write(mlxManifest, mlxText)
print("exposed Cmlx product")

// mlx-swift QuantizedLinear.biases is MLXArray?. flux.swift still appends it
// as a non-optional weight.
replaceCount(
    "vendors/flux.swift/Sources/Quantization/QuantizationUtils.swift",
    #"""
                    allWeights.append(("\(path).biases", quantizedLinear.biases))
                    if let bias = quantizedLinear.bias {
                        allWeights.append(("\(path).bias", bias))
                    }
                    
                    logger.debug("    Weight shape: \(quantizedLinear.weight.shape)")
                    logger.debug("    Scales shape: \(quantizedLinear.scales.shape)")
                    logger.debug("    Biases shape: \(quantizedLinear.biases.shape)")

"""#,
    #"""
                    if let biases = quantizedLinear.biases {
                        allWeights.append(("\(path).biases", biases))
                        logger.debug("    Biases shape: \(biases.shape)")
                    }
                    if let bias = quantizedLinear.bias {
                        allWeights.append(("\(path).bias", bias))
                    }
                    
                    logger.debug("    Weight shape: \(quantizedLinear.weight.shape)")
                    logger.debug("    Scales shape: \(quantizedLinear.scales.shape)")

"""#,
    1)
print("patched flux.swift optional biases")

// Upstream ltx-2-mlx-swift has no LTX2Pack, and the two methods NovaMLXEngine
// calls from outside the module are internal.
func makePublic(_ path: String, _ decl: String) {
    let text = read(path)
    if text.contains("    public \(decl)") { return }
    guard text.contains("    \(decl)") else { fail("\(decl) signature changed in \(path)") }
    write(path, replacingFirst(text, "    \(decl)", "    public \(decl)"))
}
makePublic("vendors/ltx2-swift/Sources/LTX2/AudioToVideo.swift", "func encodeFrozenAudio(")
makePublic("vendors/ltx2-swift/Sources/LTX2/LTX2Pipeline.swift", "func encodePrompt(")
let ltxSources = "vendors/ltx2-swift/Sources/LTX2"
let packDeclared = (FileManager.default.enumerator(atPath: ltxSources)?.allObjects as? [String] ?? [])
    .filter { $0.hasSuffix(".swift") }
    .contains { name in
        let t = read("\(ltxSources)/\(name)")
        return t.contains("enum LTX2Pack") || t.contains("struct LTX2Pack")
    }
if !packDeclared {
    write("\(ltxSources)/LTX2Pack.swift", """
        import Foundation

        /// Points an LTX2Pipeline at a prepared weight directory.
        /// Upstream does not ship this type; NovaMLXEngine calls it.
        public enum LTX2Pack {
            public static func setDistilledDefaults() {}

            public static func prepare(packDir: URL) throws -> URL {
                packDir
            }
        }

        """)
}
print("patched ltx2 public encode methods and LTX2Pack")

// mlx-swift MLXRandom.normal takes `key: (some RandomStateOrKey)?`. An
// `RandomStateOrKey?` variable is the existential `any`, which does not
// conform. Pass the MLXArray key directly. `Float * MLXArray` resolves as
// Duration multiplication on this SDK; multiply by an MLXArray scale instead.
let zControl = "vendors/zimage.swift/Sources/ZImage/Pipeline/ZImageControlPipeline.swift"
let zPipeline = "vendors/zimage.swift/Sources/ZImage/Pipeline/ZImagePipeline.swift"
func seededNormal(_ decl: String) -> String {
    """
        \(decl): MLXArray
        if let seed = request.seed {
          \(decl.split(separator: " ").last!) = MLXRandom.normal(shape, loc: Float(0), scale: Float(1), key: MLXRandom.key(seed))
        } else {
          \(decl.split(separator: " ").last!) = MLXRandom.normal(shape, loc: Float(0), scale: Float(1))
        }

    """
}
let randomKeyLine = "    let randomKey: RandomStateOrKey? = request.seed.map { MLXRandom.key($0) }\n"
replaceCount(zControl,
             randomKeyLine + "    let initialNoise = MLXRandom.normal(shape, loc: 0, scale: 1, key: randomKey)\n",
             seededNormal("let initialNoise"), 2)
replaceCount(zPipeline,
             randomKeyLine + "    var latents = MLXRandom.normal(shape, loc: 0, scale: 1, key: randomKey)\n",
             seededNormal("var latents"), 1)
let guideOld = "guidedNoise = positive + request.guidanceScale * (positive - negative)\n"
let guideNew = "guidedNoise = positive + (positive - negative) * MLXArray(request.guidanceScale)\n"
replaceCount(zControl, guideOld, guideNew, 2)
replaceCount(zPipeline, guideOld, guideNew, 1)
print("patched zimage random keys and guidance scale")

// mlx-swift-lm SwitchLinear stores weight/bias/scales/biases as internal
// @ModuleInfo properties, and QuantizedSwitchLinear has no raw-weight
// initializer. NovaMLX TIE writes those slots in place. Linear/QuantizedLinear
// keep the arrays as `let`, which TIE replaces.
let layers = "mlx-swift-lm/Libraries/MLXLMCommon/SwitchLayers.swift"
replaceCount(layers, """
    open class SwitchLinear: Module, Quantizable {
        @ModuleInfo(key: "weight") var weight: MLXArray
        @ModuleInfo(key: "bias") var bias: MLXArray?

    """, """
    open class SwitchLinear: Module, Quantizable {
        @ModuleInfo(key: "weight") public var weight: MLXArray
        @ModuleInfo(key: "bias") public var bias: MLXArray?

    """, 1)
replaceCount(layers, """
        let outputDims: Int
        let numExperts: Int

        public init(inputDims: Int, outputDims: Int, numExperts: Int, bias: Bool = true) {

    """, """
        let outputDims: Int
        let numExperts: Int
        public var tieLocalIndices: MLXArray?

        public init(inputDims: Int, outputDims: Int, numExperts: Int, bias: Bool = true) {

    """, 1)
replaceCount(layers, """
            self._weight.wrappedValue = weight
            self._bias.wrappedValue = bias
        }

    """, """
            self._weight.wrappedValue = weight
            self._bias.wrappedValue = bias
            super.init()
        }

    """, 1)
replaceCount(layers, """
    open class QuantizedSwitchLinear: SwitchLinear, Quantized {
        @ModuleInfo(key: "scales") var scales: MLXArray
        @ModuleInfo(key: "biases") var biases: MLXArray?

    """, """
    open class QuantizedSwitchLinear: SwitchLinear, Quantized {
        @ModuleInfo(key: "scales") public var scales: MLXArray
        @ModuleInfo(key: "biases") public var biases: MLXArray?

    """, 1)
let otherInit = """
        public init(
            _ other: SwitchLinear, groupSize: Int = 64, bits: Int = 4, mode: QuantizationMode = .affine
        ) {

    """
replaceCount(layers, """
        public let mode: QuantizationMode


    """ + otherInit, """
        public let mode: QuantizationMode

        public init(
            inputDims: Int, outputDims: Int, numExperts: Int,
            weight: MLXArray, scales: MLXArray, biases: MLXArray?,
            groupSize: Int, bits: Int, mode: QuantizationMode
        ) {
            self.groupSize = groupSize
            self.bits = bits
            self.mode = mode
            self._scales.wrappedValue = scales
            self._biases.wrappedValue = biases
            super.init(
                inputDims: inputDims, outputDims: outputDims, numExperts: numExperts,
                weight: weight, bias: nil)
        }


    """ + otherInit, 1)

replaceCount("vendors/mlx-swift/Source/MLXNN/Linear.swift", """
    open class Linear: Module, UnaryLayer, Quantizable {

        public let weight: MLXArray
        public let bias: MLXArray?

    """, """
    open class Linear: Module, UnaryLayer, Quantizable {

        public var weight: MLXArray
        public var bias: MLXArray?

    """, 1)
replaceCount("vendors/mlx-swift/Source/MLXNN/Quantized.swift", """
    open class QuantizedLinear: Linear, Quantized {

        public let groupSize: Int
        public let bits: Int

        public let mode: QuantizationMode
        public let scales: MLXArray
        public let biases: MLXArray?

    """, """
    open class QuantizedLinear: Linear, Quantized {

        public let groupSize: Int
        public let bits: Int

        public let mode: QuantizationMode
        public var scales: MLXArray
        public var biases: MLXArray?

    """, 1)
print("patched switch linear visibility and linear weight assignment")
